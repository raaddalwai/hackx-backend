"""
FastAPI backend bridge for the AQUILA Climate Intelligence Engine.
Wraps classify_water.py pipeline and exposes:
  POST /api/analyze       — run full pipeline, returns structured results + job_id
  GET  /api/layers/{job_id}/{layer} — GeoJSON for a specific result layer
  GET  /api/health        — liveness check
"""

import uuid
import logging
import os
import json
from datetime import datetime

import ee
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional

from classify_water import (
    resolve_gaul_boundary,
    is_coastal_city,
    validate_date_windows,
    execute_pipeline_for_roi,
)
from flood_risk_predictor import run_risk_assessment
from flood_forecast import run_7day_forecast

# ---------------------------------------------------------------------------
# INIT
# ---------------------------------------------------------------------------
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger("api")

app = FastAPI(title="AQUILA Climate Intelligence API", version="1.0.0")

# CORS — allow Vite dev server and any localhost port
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://localhost:5174",
        "http://localhost:3000",
        "https://hackx-frontend-pi.vercel.app",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory job cache: job_id → full result dict
JOB_CACHE: dict = {}

# ---------------------------------------------------------------------------
# EARTH ENGINE INIT
# ---------------------------------------------------------------------------
def init_ee():
    try:
        sa_key = os.environ.get("GEE_SERVICE_ACCOUNT_KEY")
        if sa_key:
            # Running on Render (or any server with the env var set)
            key_data = json.loads(sa_key)
            credentials = ee.ServiceAccountCredentials(
                key_data["client_email"], key_data=key_data
            )
            ee.Initialize(credentials=credentials, project='satellite-insight-engine')
            logger.info("Earth Engine initialized with service account credentials.")
        else:
            # Local development — uses Application Default Credentials
            ee.Initialize(project='satellite-insight-engine')
            logger.info("Earth Engine initialized with default credentials.")
    except Exception as e:
        logger.error(f"EE init failed: {e}. Please ensure credentials are valid.")

init_ee()

# ---------------------------------------------------------------------------
# REQUEST / RESPONSE MODELS
# ---------------------------------------------------------------------------
class AnalyzeRequest(BaseModel):
    location: str
    pre_start: str   # YYYY-MM-DD
    pre_end: str
    post_start: str
    post_end: str

class DateReport(BaseModel):
    pre_window: str
    post_window: str
    s1_pre_count: int
    s1_post_count: int

class AnalyzeResponse(BaseModel):
    job_id: str
    status: str
    city: str
    aoi_area_km2: float
    pre_water_area_km2: float
    post_water_area_km2: float
    new_flood_area_km2: float
    raw_flood_area_km2: float
    false_positive_km2: float
    flooded_pop: float
    flooded_urban_km2: float
    flood_percentage: float
    permanent_water_area_km2: float
    sar_threshold: float
    event_confidence_score: float
    confidence_category: str
    is_coastal: bool
    model_warnings: list[str]
    date_report: DateReport
    coords: list[float]  # [lat, lon]
    # ── GEE Risk Context Layers ──────────────────────────────────────────
    mean_rainfall_mm: Optional[float] = None       # CHIRPS post-event mean daily rainfall (mm)
    total_rainfall_mm: Optional[float] = None      # CHIRPS post-event total accumulated rainfall (mm)
    mean_elevation_m: Optional[float] = None       # COPERNICUS DEM mean elevation (m)
    min_elevation_m: Optional[float] = None        # COPERNICUS DEM min elevation (m)
    total_population: Optional[float] = None       # WorldPop total population in AOI
    pop_density_km2: Optional[float] = None        # Population per km²


# ---------------------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------------------
def make_s1(roi, start: str, end: str):
    return (
        ee.ImageCollection('COPERNICUS/S1_GRD')
        .filterBounds(roi)
        .filterDate(start, end)
        .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))
        .filter(ee.Filter.eq('instrumentMode', 'IW'))
    )


def compute_risk_context(roi, post_start: str, post_end: str, aoi_area_km2: float) -> dict:
    """
    Compute WorldPop population density for the AOI.
    Returns: total_population (float), pop_density_km2 (float/km²)
    """
    result = {}
    try:
        pop_col = ee.ImageCollection('WorldPop/GP/100m/pop').filterBounds(roi)
        pop_img = ee.Image(
            ee.Algorithms.If(pop_col.size().gt(0), pop_col.mosaic(), ee.Image(0))
        ).clip(roi)
        total_pop = float(
            pop_img.reduceRegion(
                reducer=ee.Reducer.sum(), geometry=roi, scale=100, maxPixels=1e9, bestEffort=True
            ).values().get(0).getInfo() or 0
        )
        result['total_population'] = round(total_pop, 0)
        result['pop_density_km2']  = round(total_pop / aoi_area_km2, 1) if aoi_area_km2 > 0 else 0.0
        logger.info(f"WorldPop: total={result['total_population']:.0f}, density={result['pop_density_km2']} /km²")
    except Exception as e:
        logger.warning(f"WorldPop population computation failed: {e}")
        result['total_population'] = None
        result['pop_density_km2']  = None
    return result


def mask_to_geojson(mask_image, roi, label: str, initial_scale: int = 90) -> dict:
    """Vectorize a binary EE mask image into a GeoJSON FeatureCollection."""
    byte_mask = mask_image.toByte().selfMask()
    
    # Retry with increasing scales if we hit the 5000 element limit
    for scale in [initial_scale, 150, 250, 400, 800]:
        try:
            vectors = byte_mask.reduceToVectors(
                geometry=roi,
                scale=scale,
                geometryType='polygon',
                eightConnected=True, # Merges diagonal pixels, creating fewer polygons
                maxPixels=1e9,
                bestEffort=True,
                tileScale=4,
            )
            geojson = vectors.getInfo()
            feature_count = len(geojson.get('features', []))
            logger.info(f"Layer '{label}' vectorized: {feature_count} features at scale {scale}m")
            
            for f in geojson.get('features', []):
                f.setdefault('properties', {})['layer'] = label
            return geojson
        except Exception as e:
            if "accumulating over 5000 elements" in str(e):
                logger.warning(f"Layer '{label}' exceeded 5000 elements at {scale}m. Retrying at coarser scale...")
                continue
            else:
                logger.error(f"mask_to_geojson failed for '{label}': {e}")
                break

    return {"type": "FeatureCollection", "features": []}

# ---------------------------------------------------------------------------
# ROUTES
# ---------------------------------------------------------------------------
@app.get("/api/health")
def health():
    return {"status": "ok", "timestamp": datetime.utcnow().isoformat()}


@app.post("/api/analyze", response_model=AnalyzeResponse)
def analyze(req: AnalyzeRequest):
    warnings: list[str] = []
    job_id = str(uuid.uuid4())
    logger.info(f"[{job_id}] Analyze request: {req.location} | pre={req.pre_start}→{req.pre_end} | post={req.post_start}→{req.post_end}")

    # 1. Resolve boundary
    try:
        roi = resolve_gaul_boundary(req.location)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=f"Boundary error: {e}")

    # Centroid for map focus
    centroid = roi.centroid(maxError=100).coordinates().getInfo()
    lon, lat = centroid[0], centroid[1]

    # 2. Coastal check
    is_coastal = is_coastal_city(roi)

    # 3. Build Sentinel-1 collections
    s1_pre  = make_s1(roi, req.pre_start,  req.pre_end)
    s1_post = make_s1(roi, req.post_start, req.post_end)

    # 4. Validate dates
    try:
        date_report_raw = validate_date_windows(
            req.pre_start, req.pre_end,
            req.post_start, req.post_end,
            s1_pre, s1_post
        )
        warnings.extend(date_report_raw.get("date_warnings", []))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=f"Date validation error: {e}")

    # 5. Run SAR-only pipeline
    res = execute_pipeline_for_roi(
        roi, s1_pre, s1_post, is_coastal=is_coastal
    )

    # 6. Extract scalars
    roi_area_km2    = roi.area(maxError=1e3).divide(1e6).getInfo()
    new_flood_km2   = res["new_flood_area_km2"].getInfo()
    raw_flood_km2   = res["raw_flood_area_km2"].getInfo()
    false_pos_km2   = res["false_positive_km2"].getInfo()
    flooded_pop     = res["flooded_pop"].getInfo()
    flooded_urban   = res["flooded_urban_km2"].getInfo()

    pre_water_km2   = res["pre_water_area_km2"].getInfo()
    post_water_km2  = res["post_water_area_km2"].getInfo()
    perm_water_km2  = res["perm_water_area_km2"].getInfo()
    sar_thresh      = res["sar_thresh"].getInfo()
    flood_pct       = round((new_flood_km2 / roi_area_km2) * 100, 2) if roi_area_km2 > 0 else 0.0

    # 7. Confidence (using new probabilistic model event score)
    conf_numeric  = round(res["event_confidence_score"].getInfo() or 0.0, 3)
    conf_category = "HIGH" if conf_numeric >= 0.04 else ("MEDIUM" if conf_numeric >= 0.015 else "LOW")

    # 8. Sanity check
    if flood_pct > 30:
        warnings.append(
            f"⚠ HARD WARNING: New flood area = {flood_pct:.1f}% of AOI. "
            "Exceeds 30% physical plausibility threshold."
        )

    # 9. Compute GEE Risk Context Layers (rainfall, elevation, population density)
    logger.info(f"[{job_id}] Computing GEE risk context layers...")
    roi_area_km2_for_density = round(roi_area_km2, 3)
    risk_ctx = compute_risk_context(roi, req.post_start, req.post_end, roi_area_km2_for_density)

    # 10. Store EE objects in job cache
    JOB_CACHE[job_id] = {
        "roi":         roi,
        "masks":       res,
        "layers": {}   # populated lazily per GET /layers request
    }

    logger.info(f"[{job_id}] Pipeline complete. Flood={new_flood_km2:.3f} km² ({flood_pct:.2f}%)")

    return AnalyzeResponse(
        job_id=job_id,
        status="SUCCESS",
        city=req.location,
        aoi_area_km2=round(roi_area_km2, 3),
        pre_water_area_km2=round(pre_water_km2, 3),
        post_water_area_km2=round(post_water_km2, 3),
        new_flood_area_km2=round(new_flood_km2, 3),
        raw_flood_area_km2=round(raw_flood_km2, 3),
        false_positive_km2=round(false_pos_km2, 3),
        flooded_pop=round(flooded_pop, 0),
        flooded_urban_km2=round(flooded_urban, 3),
        flood_percentage=flood_pct,
        permanent_water_area_km2=round(perm_water_km2, 3),
        sar_threshold=round(sar_thresh, 2),
        event_confidence_score=conf_numeric,
        confidence_category=conf_category,
        is_coastal=is_coastal,
        model_warnings=warnings,
        date_report=DateReport(**{
            k: v for k, v in date_report_raw.items() if k != "date_warnings"
        }),
        coords=[lat, lon],
        # GEE Risk Context
        mean_rainfall_mm=risk_ctx.get('mean_rainfall_mm'),
        total_rainfall_mm=risk_ctx.get('total_rainfall_mm'),
        mean_elevation_m=risk_ctx.get('mean_elevation_m'),
        min_elevation_m=risk_ctx.get('min_elevation_m'),
        total_population=risk_ctx.get('total_population'),
        pop_density_km2=risk_ctx.get('pop_density_km2'),
    )



@app.get("/api/layers/{job_id}/{layer_name}")
def get_layer(job_id: str, layer_name: str):
    """Return GeoJSON for a pipeline result layer. Results are cached after first fetch."""
    if job_id not in JOB_CACHE:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found or expired.")

    job = JOB_CACHE[job_id]
    roi   = job["roi"]
    masks = job["masks"]
    cache = job["layers"]

    # Return cached result
    if layer_name in cache:
        return cache[layer_name]

    # Map layer name → EE image
    layer_map = {
        "flood":   masks.get("flood_mask"),
        "perm":    masks.get("permanent_water_mask"),
        "pre":     masks.get("pre_clean_mask"),
        "post":    masks.get("post_clean_mask"),
        "sar":     masks.get("sar_mask"),
    }

    # Special case: heatmap (confidence) — return as quantile bins
    if layer_name == "heatmap":
        img = masks.get("flood_confidence_map")
        if img is None:
            raise HTTPException(status_code=400, detail="Confidence mask unavailable.")
        geojson = mask_to_geojson(img.gt(0), roi, "heatmap", initial_scale=90)
        cache["heatmap"] = geojson
        return geojson

    if layer_name not in layer_map or layer_map[layer_name] is None:
        raise HTTPException(status_code=400, detail=f"Unknown or unavailable layer: '{layer_name}'")

    geojson = mask_to_geojson(layer_map[layer_name], roi, layer_name, initial_scale=60)
    cache[layer_name] = geojson
    return geojson


# ---------------------------------------------------------------------------
# RISK ASSESSMENT ENDPOINT
# ---------------------------------------------------------------------------
RISK_CACHE: dict = {}


class RiskRequest(BaseModel):
    location: str
    post_start: str
    post_end: str


class RiskResponse(BaseModel):
    risk_job_id: str
    city: str
    risk_score_pct: float
    risk_category: str
    at_risk_area_km2: float
    at_risk_pop: float
    aoi_area_km2: float
    factor_history_pct: float
    factor_elevation_pct: float
    factor_rainfall_pct: float
    factor_proximity_pct: float
    coords: list[float]


@app.post("/api/risk", response_model=RiskResponse)
def assess_risk(req: RiskRequest):
    """
    4-factor algorithmic flood risk assessment.
    Weights: history 40% + elevation 25% + rainfall 20% + water-proximity 15%.
    """
    risk_job_id = str(uuid.uuid4())
    logger.info(f"[RISK {risk_job_id[:8]}] Starting for '{req.location}'")

    try:
        roi = resolve_gaul_boundary(req.location)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=f"Boundary error: {e}")

    centroid     = roi.centroid(maxError=100).coordinates().getInfo()
    lon, lat     = centroid[0], centroid[1]
    aoi_area_km2 = round(roi.area(maxError=1e3).divide(1e6).getInfo(), 2)

    try:
        pop_col   = ee.ImageCollection('WorldPop/GP/100m/pop').filterBounds(roi)
        pop_img   = ee.Image(ee.Algorithms.If(pop_col.size().gt(0), pop_col.mosaic(), ee.Image(0))).clip(roi)
        total_pop = float(pop_img.reduceRegion(
            reducer=ee.Reducer.sum(), geometry=roi, scale=100, maxPixels=1e9, bestEffort=True
        ).values().get(0).getInfo() or 0)
    except Exception as e:
        logger.warning(f"WorldPop failed: {e}")
        total_pop = 0.0

    try:
        risk = run_risk_assessment(
            roi=roi, post_start=req.post_start, post_end=req.post_end,
            aoi_area_km2=aoi_area_km2, total_population=total_pop,
        )
    except Exception as e:
        logger.error(f"Risk assessment error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

    RISK_CACHE[risk_job_id] = risk["risk_zones_geojson"]

    return RiskResponse(
        risk_job_id=risk_job_id,
        city=req.location,
        risk_score_pct=risk["risk_score_pct"],
        risk_category=risk["risk_category"],
        at_risk_area_km2=risk["at_risk_area_km2"],
        at_risk_pop=risk["at_risk_pop"],
        aoi_area_km2=aoi_area_km2,
        factor_history_pct=risk["factor_history"],
        factor_elevation_pct=risk["factor_elevation"],
        factor_rainfall_pct=risk["factor_rainfall"],
        factor_proximity_pct=risk["factor_proximity"],
        coords=[lat, lon],
    )


@app.get("/api/risk-zones/{risk_job_id}")
def get_risk_zones(risk_job_id: str):
    """Return severity-tagged GeoJSON polygons for at-risk zones."""
    if risk_job_id not in RISK_CACHE:
        raise HTTPException(status_code=404, detail=f"Risk job '{risk_job_id}' not found.")
    return RISK_CACHE[risk_job_id]


# ---------------------------------------------------------------------------
# 7-DAY FLOOD FORECAST ENDPOINT
# ---------------------------------------------------------------------------
FORECAST_CACHE: dict = {}


class ForecastRequest(BaseModel):
    location: str


class BiasBreakdown(BaseModel):
    elevation_bias_pct: float
    rainfall_bias_pct: float
    proximity_bias_pct: float
    soil_bias_pct: float
    regression_contrib_pct: float


class HistoricalSignal(BaseModel):
    date: str
    flood_frac: float
    rain_mm: float


class ForecastResponse(BaseModel):
    forecast_job_id: str
    city: str
    flood_probability_pct: float       # 0-100 %
    rain_probability_pct: float        # 0-100 %
    expected_rain_7d_mm: float         # projected 7-day accumulated rainfall
    risk_category: str                 # LOW / MODERATE / HIGH / CRITICAL
    trend_slope: float                 # SAR flood fraction slope (positive = worsening)
    at_risk_area_km2: float
    at_risk_pop: float
    aoi_area_km2: float
    bias_breakdown: BiasBreakdown
    historical_signals: list[HistoricalSignal]
    coords: list[float]


@app.post("/api/forecast", response_model=ForecastResponse)
def forecast_flood(req: ForecastRequest):
    """
    7-day flood probability forecast using 5-year OLS trend regression on
    Sentinel-1 SAR historical signal + GEE bias corrections:
      - Elevation (DEM GLO-30)
      - Rainfall anomaly (CHIRPS)
      - Water proximity (JRC)
      - Soil saturation proxy (30-day CHIRPS sum)
    """
    import datetime as dt
    forecast_job_id = str(uuid.uuid4())
    logger.info(f"[FORECAST {forecast_job_id[:8]}] Starting for '{req.location}'")

    try:
        roi = resolve_gaul_boundary(req.location)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=f"Boundary error: {e}")

    centroid     = roi.centroid(maxError=100).coordinates().getInfo()
    lon, lat     = centroid[0], centroid[1]
    aoi_area_km2 = round(roi.area(maxError=1e3).divide(1e6).getInfo(), 2)

    # No season params needed — forecast uses most-recent S1 passes (last 20 days)
    now = dt.datetime.utcnow()

    # Total population for at-risk-pop scaling
    try:
        pop_col   = ee.ImageCollection('WorldPop/GP/100m/pop').filterBounds(roi)
        pop_img   = ee.Image(ee.Algorithms.If(pop_col.size().gt(0), pop_col.mosaic(), ee.Image(0))).clip(roi)
        total_pop = float(pop_img.reduceRegion(
            reducer=ee.Reducer.sum(), geometry=roi, scale=100, maxPixels=1e9, bestEffort=True
        ).values().get(0).getInfo() or 0)
    except Exception as e:
        logger.warning(f"WorldPop failed: {e}")
        total_pop = 0.0

    try:
        result = run_7day_forecast(
            roi=roi,
            aoi_area_km2=aoi_area_km2,
            total_population=total_pop,
        )
    except Exception as e:
        logger.error(f"Forecast error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

    FORECAST_CACHE[forecast_job_id] = result["forecast_zones_geojson"]
    logger.info(f"[FORECAST {forecast_job_id[:8]}] flood={result['flood_probability_pct']}% ({result['risk_category']})")

    return ForecastResponse(
        forecast_job_id=forecast_job_id,
        city=req.location,
        flood_probability_pct=result["flood_probability_pct"],
        rain_probability_pct=result["rain_probability_pct"],
        expected_rain_7d_mm=result["expected_rain_7d_mm"],
        risk_category=result["risk_category"],
        trend_slope=result["trend_slope"],
        at_risk_area_km2=result["at_risk_area_km2"],
        at_risk_pop=result["at_risk_pop"],
        aoi_area_km2=aoi_area_km2,
        bias_breakdown=BiasBreakdown(**result["bias_breakdown"]),
        historical_signals=[HistoricalSignal(**s) for s in result["historical_signals"]],
        coords=[lat, lon],
    )


@app.get("/api/forecast-zones/{forecast_job_id}")
def get_forecast_zones(forecast_job_id: str):
    """Return forecast at-risk zone GeoJSON for map rendering."""
    if forecast_job_id not in FORECAST_CACHE:
        raise HTTPException(status_code=404, detail=f"Forecast job '{forecast_job_id}' not found.")
    return FORECAST_CACHE[forecast_job_id]

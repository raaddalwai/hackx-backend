"""
flood_risk_predictor.py
─────────────────────────────────────────────────────────────────────────────
Algorithmic Flood Risk Prediction Engine — NO machine learning.

Algorithm:
    Weights (must sum to 1.0):
        W1 = 0.40  Historical flood frequency   (SAR — past 5 same-season years)
        W2 = 0.25  Elevation risk               (COPERNICUS DEM GLO-30)
        W3 = 0.20  Rainfall anomaly             (CHIRPS daily)
        W4 = 0.15  Proximity to water bodies    (JRC Global Surface Water)

    risk_score (0–100 %) = (W1×freq + W2×elev + W3×rain + W4×prox) × 100

Risk Categories:
    0–25%   → LOW
    25–50%  → MEDIUM
    50–75%  → HIGH
    75–100% → CRITICAL

At-Risk Zone GeoJSON:
    Pixels where risk_score > 50 % are vectorized and returned as a GeoJSON
    FeatureCollection. Properties include risk_pct per polygon. These are
    rendered as red/orange circles on the frontend map.
─────────────────────────────────────────────────────────────────────────────
"""

import ee
import logging
import math

logger = logging.getLogger("flood_risk_predictor")

# ── Scoring weights ──────────────────────────────────────────────────────────
W_HISTORY    = 0.40   # Historical SAR flood frequency
W_ELEVATION  = 0.25   # Low-elevation terrain
W_RAINFALL   = 0.20   # CHIRPS rainfall anomaly vs. long-term mean
W_PROXIMITY  = 0.15   # Distance to permanent water bodies

# ── Thresholds ───────────────────────────────────────────────────────────────
ELEV_MAX_RISK_M    = 5.0      # Below 5m → elevation risk = 1.0
ELEV_ZERO_RISK_M   = 50.0     # Above 50m → elevation risk = 0.0
PROX_MAX_RISK_M    = 500.0    # Within 500m of water → proximity risk = 1.0
PROX_ZERO_RISK_M   = 5000.0   # Beyond 5km → proximity risk = 0.0
RAINFALL_NORM_MM   = 200.0    # 200 mm/month = normalise rainfall anomaly to 0–1
RISK_ZONE_THRESHOLD = 0.45    # Pixels above this score → included in at-risk GeoJSON


def _risk_category(risk_pct: float) -> str:
    if risk_pct >= 75:
        return "CRITICAL"
    elif risk_pct >= 50:
        return "HIGH"
    elif risk_pct >= 25:
        return "MEDIUM"
    return "LOW"


def _compute_historical_flood_frequency(roi, post_month: int, post_day_range: tuple, n_years: int = 5) -> ee.Image:
    """
    For each of the past n_years years, build a Sentinel-1 SAR composite for
    the same seasonal window and apply a fixed flood threshold (−16 dB VV).
    Returns a 0–1 image: fraction of years each pixel was classified as flooded.

    Parameters
    ----------
    roi : ee.Geometry
    post_month : int — month number of the post-event window (1-12)
    post_day_range : tuple — (start_day, end_day) within the month
    n_years : int — how many historical years to look back (default 5)
    """
    import datetime
    current_year = datetime.datetime.utcnow().year
    flood_stack = []

    for offset in range(1, n_years + 1):
        year = current_year - offset
        m_str = str(post_month).zfill(2)
        d1    = str(post_day_range[0]).zfill(2)
        d2    = str(post_day_range[1]).zfill(2)
        start = f"{year}-{m_str}-{d1}"
        end   = f"{year}-{m_str}-{d2}"

        try:
            col = (
                ee.ImageCollection("COPERNICUS/S1_GRD")
                .filterBounds(roi)
                .filterDate(start, end)
                .filter(ee.Filter.eq("instrumentMode", "IW"))
                .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
                .select("VV")
            )
            # Use server-side conditional: if collection non-empty, apply threshold
            median_vv  = col.median().clip(roi)
            flood_mask = median_vv.lt(-16.0).unmask(0)          # 1 = flooded, 0 = dry
            flood_stack.append(flood_mask)
        except Exception as e:
            logger.warning(f"Historical SAR for year {year} failed: {e}. Skipping.")

    if not flood_stack:
        return ee.Image(0.0).clip(roi).rename("freq_score")

    # Stack all binary masks → mean = fraction of years flooded (0–1)
    stacked = ee.ImageCollection(flood_stack).mean().clip(roi)
    return stacked.rename("freq_score")


def _compute_elevation_score(roi) -> ee.Image:
    """
    Elevation risk: linearly ramps from 1.0 at 0m to 0.0 at 50m.
    Below sea level → clamp to 1.0; above 50m → clamp to 0.0.
    """
    dem = ee.ImageCollection("COPERNICUS/DEM/GLO30").filterBounds(roi).mosaic().select("DEM").clip(roi)
    # Normalize: score = (ELEV_ZERO_RISK - elev) / (ELEV_ZERO_RISK - ELEV_MAX_RISK)
    score = (
        ee.Image(ELEV_ZERO_RISK_M).subtract(dem)
        .divide(ELEV_ZERO_RISK_M - ELEV_MAX_RISK_M)
        .clamp(0, 1)
    )
    return score.rename("elev_score")


def _compute_rainfall_score(roi, post_start: str, post_end: str) -> ee.Image:
    """
    CHIRPS rainfall anomaly score.
    Method: mean daily rainfall in post-event window normalised to RAINFALL_NORM_MM.
    Score = min(mean_daily_rainfall / RAINFALL_NORM_MM, 1.0)
    """
    try:
        chirps = (
            ee.ImageCollection("UCSB-CHG/CHIRPS/DAILY")
            .filterDate(post_start, post_end)
            .filterBounds(roi)
            .select("precipitation")
        )
        mean_rain = chirps.mean().clip(roi)
        score = mean_rain.divide(RAINFALL_NORM_MM).clamp(0, 1)
        return score.unmask(0).rename("rain_score")
    except Exception as e:
        logger.warning(f"CHIRPS rainfall score failed: {e}. Using zero.")
        return ee.Image(0.0).clip(roi).rename("rain_score")


def _compute_water_proximity_score(roi) -> ee.Image:
    """
    Proximity to JRC permanent water bodies.
    Uses distance transform: pixels within PROX_MAX_RISK_M get score 1.0,
    linearly decreasing to 0.0 at PROX_ZERO_RISK_M.
    """
    gsw = ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("occurrence")
    perm_water = gsw.unmask(0).gt(80).clip(roi)   # 1 = permanent water

    # Distance from nearest permanent water pixel (metres)
    dist = perm_water.Not().cumulativeCost(
        source=perm_water,
        maxDistance=PROX_ZERO_RISK_M
    ).clip(roi)

    # Invert: close → high score
    score = (
        ee.Image(PROX_ZERO_RISK_M).subtract(dist)
        .divide(PROX_ZERO_RISK_M - PROX_MAX_RISK_M)
        .clamp(0, 1)
    )
    return score.unmask(0).rename("prox_score")


def run_risk_assessment(
    roi: ee.Geometry,
    post_start: str,
    post_end: str,
    aoi_area_km2: float,
    total_population: float,
) -> dict:
    """
    Main entry point. Runs all four scoring sub-algorithms and combines them
    into a final risk raster and scalar metrics.

    Parameters
    ----------
    roi : ee.Geometry
        Administrative boundary (output of resolve_gaul_boundary).
    post_start, post_end : str
        Post-event date window (ISO-8601). Used for rainfall + historical lookup.
    aoi_area_km2 : float
        AOI area in km² (pre-computed in api.py).
    total_population : float
        Total population of the AOI (from WorldPop, pre-computed).

    Returns
    -------
    dict with keys:
        risk_score_pct    float   — mean risk across AOI (0–100 %)
        risk_category     str     — LOW / MEDIUM / HIGH / CRITICAL
        at_risk_area_km2  float   — area where risk > threshold (km²)
        at_risk_pop       float   — estimated population in at-risk zone
        factor_history    float   — historical frequency component (0–100 %)
        factor_elevation  float   — elevation component (0–100 %)
        factor_rainfall   float   — rainfall component (0–100 %)
        factor_proximity  float   — water proximity component (0–100 %)
        risk_zones_geojson dict   — GeoJSON FeatureCollection of at-risk polygons
    """
    import datetime

    # Parse post_start to extract month + day range for historical lookup
    try:
        dt_start = datetime.datetime.strptime(post_start, "%Y-%m-%d")
        dt_end   = datetime.datetime.strptime(post_end,   "%Y-%m-%d")
        post_month     = dt_start.month
        post_day_range = (dt_start.day, min(dt_end.day, 28))
    except Exception:
        post_month, post_day_range = 8, (1, 28)

    logger.info("Computing historical flood frequency (5-year SAR lookback)...")
    freq_score = _compute_historical_flood_frequency(roi, post_month, post_day_range, n_years=5)

    logger.info("Computing elevation risk score...")
    elev_score = _compute_elevation_score(roi)

    logger.info("Computing rainfall anomaly score...")
    rain_score = _compute_rainfall_score(roi, post_start, post_end)

    logger.info("Computing water proximity score...")
    prox_score = _compute_water_proximity_score(roi)

    # ── Combine into composite risk image ────────────────────────────────────
    risk_image = (
        freq_score.multiply(W_HISTORY)
        .add(elev_score.multiply(W_ELEVATION))
        .add(rain_score.multiply(W_RAINFALL))
        .add(prox_score.multiply(W_PROXIMITY))
        .clamp(0, 1)
        .rename("risk_score")
    )

    # ── Scalar mean of each component across AOI ─────────────────────────────
    def _mean(img, band):
        result = img.select(band).reduceRegion(
            reducer=ee.Reducer.mean(), geometry=roi, scale=500, maxPixels=1e9, bestEffort=True
        ).get(band)
        return float(ee.Number(ee.Algorithms.If(ee.Algorithms.IsEqual(result, None), 0, result)).getInfo() or 0)

    factor_history   = round(_mean(freq_score, "freq_score") * 100, 1)
    factor_elevation = round(_mean(elev_score, "elev_score") * 100, 1)
    factor_rainfall  = round(_mean(rain_score, "rain_score") * 100, 1)
    factor_proximity = round(_mean(prox_score, "prox_score") * 100, 1)

    risk_mean = (
        factor_history   * W_HISTORY  +
        factor_elevation * W_ELEVATION +
        factor_rainfall  * W_RAINFALL  +
        factor_proximity * W_PROXIMITY
    )
    risk_score_pct = round(risk_mean, 1)
    risk_category  = _risk_category(risk_score_pct)

    # ── At-risk zone (risk > threshold) ─────────────────────────────────────
    at_risk_mask = risk_image.gt(RISK_ZONE_THRESHOLD).selfMask()

    pixel_area    = ee.Image.pixelArea()
    at_risk_area_m2 = (
        at_risk_mask.multiply(pixel_area)
        .reduceRegion(reducer=ee.Reducer.sum(), geometry=roi, scale=500, maxPixels=1e9, bestEffort=True)
        .values().get(0)
    )
    at_risk_area_km2 = round(float(ee.Number(at_risk_area_m2).getInfo() or 0) / 1e6, 2)

    # Estimated population in at-risk zone
    pop_col = ee.ImageCollection("WorldPop/GP/100m/pop").filterBounds(roi)
    pop_img = ee.Image(
        ee.Algorithms.If(pop_col.size().gt(0), pop_col.mosaic(), ee.Image(0))
    ).clip(roi)
    at_risk_pop_raw = (
        pop_img.updateMask(at_risk_mask)
        .reduceRegion(reducer=ee.Reducer.sum(), geometry=roi, scale=500, maxPixels=1e9, bestEffort=True)
        .values().get(0)
    )
    at_risk_pop = round(float(ee.Number(at_risk_pop_raw).getInfo() or 0), 0)

    # ── Vectorize at-risk zones for map rendering ────────────────────────────
    # Use risk bins: MEDIUM (0.25–0.50) and HIGH (0.50–1.0) as separate features
    risk_zones_geojson = {"type": "FeatureCollection", "features": []}
    try:
        # Quantize into 3 severity levels for coloured rendering
        severity = (
            risk_image.multiply(0)                              # base = 0
            .where(risk_image.gt(0.25), 1)                     # MEDIUM
            .where(risk_image.gt(0.50), 2)                     # HIGH
            .where(risk_image.gt(0.75), 3)                     # CRITICAL
            .selfMask()
            .toByte()
        )
        for scale in [500, 800, 1200]:
            try:
                vectors = severity.reduceToVectors(
                    geometry=roi,
                    scale=scale,
                    geometryType="polygon",
                    eightConnected=True,
                    maxPixels=1e9,
                    bestEffort=True,
                    tileScale=4,
                )
                gj = vectors.getInfo()
                # Tag each feature with its severity label
                for f in gj.get("features", []):
                    lvl = f.get("properties", {}).get("label", 0)
                    f["properties"]["severity"] = ["NONE", "MEDIUM", "HIGH", "CRITICAL"][int(lvl)]
                    f["properties"]["risk_pct"]  = round(risk_score_pct, 1)
                risk_zones_geojson = gj
                logger.info(f"Risk zones vectorized: {len(gj.get('features', []))} features at {scale}m")
                break
            except Exception as ve:
                if "5000 elements" in str(ve):
                    logger.warning(f"Risk zone vectorization exceeded 5000 at {scale}m. Retrying...")
                    continue
                raise
    except Exception as e:
        logger.warning(f"Risk zone vectorization failed: {e}")

    logger.info(
        f"Risk assessment complete: score={risk_score_pct}% ({risk_category}), "
        f"at_risk_area={at_risk_area_km2} km², at_risk_pop={at_risk_pop:.0f}"
    )

    return {
        "risk_score_pct":    risk_score_pct,
        "risk_category":     risk_category,
        "at_risk_area_km2":  at_risk_area_km2,
        "at_risk_pop":       at_risk_pop,
        "factor_history":    factor_history,
        "factor_elevation":  factor_elevation,
        "factor_rainfall":   factor_rainfall,
        "factor_proximity":  factor_proximity,
        "risk_zones_geojson": risk_zones_geojson,
    }

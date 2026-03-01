"""
flood_forecast.py
─────────────────────────────────────────────────────────────────────────────
7-Day Flood Probability Forecasting Engine — pure algorithm, NO ML model.

Method: Biased Linear Regression over 5-point Historical Signal
─────────────────────────────────────────────────────────────────────────────

Step 1 — Historical Signal (5 datapoints, one per past year):
    For each of the last 5 years, query the same seasonal window via:
      a) Sentinel-1 SAR: fraction of AOI flagged as flooded (VV < -16 dB)
      b) CHIRPS rainfall:  mean daily precipitation in that same window

Step 2 — Biased Linear Regression:
    Fit a linear trend (slope + intercept) over the 5 historical SAR values.
    Then project 1 week ahead:
        projected_flood_fraction = intercept + slope × (n+1)

Step 3 — GEE Parameter Biases (additive corrections):
    Each factor below adds or subtracts from the raw projection:

    bias_elevation  = W_ELEV × (1 - mean_elevation_norm)
        → Low-lying terrain increases risk (max +15%)
    bias_rainfall   = W_RAIN × recent_rain_anomaly
        → Recent CHIRPS rainfall vs. historical mean (max +20%)
    bias_proximity  = W_PROX × fraction_within_500m_of_water
        → AOI water body coverage (max +10%)
    bias_soil       = W_SOIL × soil_saturation_proxy
        → Running 30-day rainfall as soil saturation proxy (max +5%)

    Weights (sum = 0.50, complementing the 0.50 from linear regression):
        W_ELEV  = 0.15
        W_RAIN  = 0.20
        W_PROX  = 0.10
        W_SOIL  = 0.05

Step 4 — Final Forecast:
    flood_probability_pct = clip( (projected * 50) + biases * 100, 0, 100 )

    rain_probability_pct  = based on rainfall anomaly + trend
    expected_rainfall_mm  = projected 7-day accumulated rainfall

    risk_category:
        0-25 %  → LOW
        25-50%  → MODERATE
        50-75%  → HIGH
        75-100% → CRITICAL

Output at-risk zones (pixels where flood probability > 40%) are vectorized
and returned as a GeoJSON FeatureCollection for map rendering.
─────────────────────────────────────────────────────────────────────────────
"""

import ee
import logging
import datetime
import math

logger = logging.getLogger("flood_forecast")

# ── Bias weights (these plus the 0.5 regression component = final score) ────
W_ELEV  = 0.15   # elevation risk bias
W_RAIN  = 0.20   # recent rainfall anomaly bias
W_PROX  = 0.10   # water proximity bias
W_SOIL  = 0.05   # soil saturation proxy bias

# ── Physical thresholds ───────────────────────────────────────────────────────
SAR_FLOOD_DB       = -16.0    # VV threshold for flood classification
ELEV_HIGH_RISK_M   = 10.0     # below this = elevated risk
ELEV_NORM_M        = 80.0     # normalise elevation to this ceiling
RAIN_NORM_MM       = 15.0     # mm/day — normalise rainfall anomaly to this
PROX_WATER_M       = 500.0    # proximity threshold for bias


def _iso(year: int, month: int, day: int) -> str:
    return f"{year}-{str(month).zfill(2)}-{str(day).zfill(2)}"


def _ols_slope_intercept(y: list) -> tuple:
    """
    Simple 1D OLS: fit y = a + b*x where x = 1..n.
    Returns (slope b, intercept a).
    If only one point or all same, returns (0, mean(y)).
    """
    n = len(y)
    if n < 2:
        return (0.0, y[0] if y else 0.0)
    x = list(range(1, n + 1))
    x_mean = sum(x) / n
    y_mean = sum(y) / n
    num = sum((xi - x_mean) * (yi - y_mean) for xi, yi in zip(x, y))
    denom = sum((xi - x_mean) ** 2 for xi in x)
    slope = num / denom if denom != 0 else 0.0
    intercept = y_mean - slope * x_mean
    return (slope, intercept)


def _gather_recent_signals(roi, max_images: int = 10, lookback_days: int = 90) -> list:
    """
    Pull the latest (up to max_images) individual Sentinel-1 IW VV acquisitions
    over the AOI from the last lookback_days window.

    For each S1 pass we:
      1. Compute the flood fraction of that single image (VV < SAR_FLOOD_DB)
      2. Query CHIRPS for a ±3-day window around that overpass date

    Returns list sorted oldest → newest:
        [{ 'date': 'YYYY-MM-DD', 'flood_frac': float, 'rain_mm': float }, ...]
    """
    now       = datetime.datetime.utcnow().date()
    start_dt  = now - datetime.timedelta(days=lookback_days)
    start     = start_dt.isoformat()
    end       = now.isoformat()

    # Get a list of all S1 images in the window, sorted newest first
    col = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(roi)
        .filterDate(start, end)
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .select("VV")
        .sort("system:time_start", False)   # newest first
    )

    total = col.size().getInfo()
    if total == 0:
        logger.warning(f"No S1 images found in last {lookback_days} days over AOI.")
        return []

    take = min(max_images, total)
    logger.info(f"Found {total} S1 images; using the latest {take}.")

    img_list = col.toList(take)
    signals  = []

    # Load JRC permanent water mask ONCE — pixels with >80% occurrence are
    # always wet (rivers, reservoirs) and should NOT count as "flood".
    # This is the same masking the main detect pipeline uses.
    try:
        jrc_perm  = (
            ee.Image("JRC/GSW1_4/GlobalSurfaceWater")
            .select("occurrence").unmask(0).lt(80)   # True = NOT permanent water
            .clip(roi)
        )
    except Exception:
        jrc_perm = None

    for i in range(take - 1, -1, -1):          # iterate oldest → newest
        img = ee.Image(img_list.get(i))

        # ── Acquisition date ──────────────────────────────────────────────────
        ts_ms   = img.get("system:time_start").getInfo()
        acq_dt  = datetime.datetime.utcfromtimestamp(ts_ms / 1000).date()
        acq_str = acq_dt.isoformat()

        # ── SAR flood fraction (permanent water masked out) ───────────────────
        flood_frac = 0.0
        try:
            vv      = img.clip(roi)
            flooded = vv.lt(SAR_FLOOD_DB).unmask(0)
            # Strip permanent water pixels so baseline ~= 0 in dry conditions
            if jrc_perm is not None:
                flooded = flooded.updateMask(jrc_perm).unmask(0)
            n_total = float(flooded.reduceRegion(
                reducer=ee.Reducer.count(), geometry=roi, scale=500, maxPixels=1e9, bestEffort=True
            ).values().get(0).getInfo() or 1)
            n_flood = float(flooded.reduceRegion(
                reducer=ee.Reducer.sum(), geometry=roi, scale=500, maxPixels=1e9, bestEffort=True
            ).values().get(0).getInfo() or 0)
            flood_frac = n_flood / n_total if n_total > 0 else 0.0
        except Exception as e:
            logger.warning(f"SAR flood frac failed for {acq_str}: {e}")

        # ── CHIRPS around overpass (±3 days) ─────────────────────────────────
        rain_mm = 0.0
        try:
            c_start = (acq_dt - datetime.timedelta(days=3)).isoformat()
            c_end   = (acq_dt + datetime.timedelta(days=3)).isoformat()
            chirps  = (
                ee.ImageCollection("UCSB-CHG/CHIRPS/DAILY")
                .filterDate(c_start, c_end).filterBounds(roi).select("precipitation")
            )
            if chirps.size().getInfo() > 0:
                rain_val = chirps.mean().clip(roi).reduceRegion(
                    reducer=ee.Reducer.mean(), geometry=roi, scale=5000, maxPixels=1e9, bestEffort=True
                ).get("precipitation")
                rain_mm = float(ee.Number(rain_val).getInfo() or 0)
        except Exception as e:
            logger.warning(f"CHIRPS failed for {acq_str}: {e}")

        signals.append({"date": acq_str, "flood_frac": flood_frac, "rain_mm": rain_mm})
        logger.info(f"SAR pass {acq_str}: flood_frac={flood_frac:.3f}, rain={rain_mm:.1f} mm/day")

    return signals


def _compute_biases(roi) -> dict:
    """
    Compute static GEE-based bias corrections for the AOI.
    Soil saturation = last 30 days of CHIRPS from today.
    """
    biases = {"bias_elevation": 0.0, "bias_proximity": 0.0, "bias_soil": 0.0}

    # Elevation bias
    try:
        dem = ee.ImageCollection("COPERNICUS/DEM/GLO30").filterBounds(roi).mosaic().select("DEM").clip(roi)
        mean_elev = float(dem.reduceRegion(
            reducer=ee.Reducer.mean(), geometry=roi, scale=500, maxPixels=1e9, bestEffort=True
        ).get("DEM").getInfo() or 50)
        biases["bias_elevation"] = max(0.0, min(1.0, (ELEV_NORM_M - mean_elev) / ELEV_NORM_M))
    except Exception as e:
        logger.warning(f"Elevation bias failed: {e}")

    # Water proximity bias
    try:
        gsw   = ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("occurrence")
        perm  = gsw.unmask(0).gt(80).clip(roi)
        dist  = perm.Not().cumulativeCost(source=perm, maxDistance=PROX_WATER_M + 100).clip(roi)
        near  = dist.lt(PROX_WATER_M).unmask(0)
        total = float(near.reduceRegion(reducer=ee.Reducer.count(), geometry=roi, scale=500, maxPixels=1e9, bestEffort=True).values().get(0).getInfo() or 1)
        close = float(near.reduceRegion(reducer=ee.Reducer.sum(),   geometry=roi, scale=500, maxPixels=1e9, bestEffort=True).values().get(0).getInfo() or 0)
        biases["bias_proximity"] = close / total if total > 0 else 0.0
    except Exception as e:
        logger.warning(f"Proximity bias failed: {e}")

    # Soil saturation: last 30 days of CHIRPS from today
    try:
        now       = datetime.datetime.utcnow().date()
        soil_end  = now.isoformat()
        soil_start= (now - datetime.timedelta(days=30)).isoformat()
        chirps_30 = (
            ee.ImageCollection("UCSB-CHG/CHIRPS/DAILY")
            .filterDate(soil_start, soil_end).filterBounds(roi).select("precipitation")
        )
        if chirps_30.size().getInfo() > 0:
            total_rain_30 = float(chirps_30.sum().clip(roi)
                .reduceRegion(reducer=ee.Reducer.mean(), geometry=roi, scale=5000, maxPixels=1e9, bestEffort=True)
                .get("precipitation").getInfo() or 0)
            biases["bias_soil"] = min(1.0, total_rain_30 / 200.0)
    except Exception as e:
        logger.warning(f"Soil saturation bias failed: {e}")

    return biases


def _build_forecast_raster(roi, flood_prob_raw: float) -> dict:
    """Severity-tagged GeoJSON of at-risk zones scaled by forecast probability."""
    result = {"type": "FeatureCollection", "features": []}
    try:
        dem    = ee.ImageCollection("COPERNICUS/DEM/GLO30").filterBounds(roi).mosaic().select("DEM").clip(roi)
        gsw    = ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("occurrence")
        perm   = gsw.unmask(0).gt(80).clip(roi)

        elev_risk  = (ee.Image(ELEV_NORM_M).subtract(dem)).divide(ELEV_NORM_M).clamp(0, 1)
        prox_dist  = perm.Not().cumulativeCost(source=perm, maxDistance=5000).clip(roi)
        prox_risk  = (ee.Image(5000.0).subtract(prox_dist)).divide(4500.0).clamp(0, 1)

        composite  = elev_risk.multiply(0.6).add(prox_risk.multiply(0.4))
        # Scale by the forecast probability so high-prob = more area flagged
        scale_factor = flood_prob_raw / 100.0
        risk_img   = composite.multiply(scale_factor + 0.3).clamp(0, 1)

        severity   = (
            risk_img.multiply(0)
            .where(risk_img.gt(0.25), 1)
            .where(risk_img.gt(0.50), 2)
            .where(risk_img.gt(0.75), 3)
            .selfMask().toByte()
        )

        for scale in [500, 800, 1200, 2000]:
            try:
                vectors = severity.reduceToVectors(
                    geometry=roi, scale=scale, geometryType="polygon",
                    eightConnected=True, maxPixels=1e9, bestEffort=True, tileScale=4,
                )
                gj = vectors.getInfo()
                for f in gj.get("features", []):
                    lvl = int(f.get("properties", {}).get("label", 0))
                    f["properties"]["severity"] = ["NONE", "MODERATE", "HIGH", "CRITICAL"][lvl]
                    f["properties"]["flood_prob_pct"] = round(flood_prob_raw, 1)
                logger.info(f"Forecast zones: {len(gj.get('features', []))} features at {scale}m")
                result = gj
                break
            except Exception as ve:
                if "5000 elements" in str(ve):
                    continue
                raise
    except Exception as e:
        logger.warning(f"Forecast raster failed: {e}")
    return result


def run_7day_forecast(
    roi: ee.Geometry,
    aoi_area_km2: float,
    total_population: float,
    max_images: int = 10,
) -> dict:
    """
    Run the 7-day flood forecast for an AOI using the latest satellite passes.

    Pulls up to max_images recent Sentinel-1 IW VV acquisitions (last 90 days),
    runs OLS linear regression on per-image flood fractions, projects one step
    forward, then adds GEE bias corrections.
    """
    logger.info(f"Gathering latest {max_images} S1 passes (20-day window)...")
    signals = _gather_recent_signals(roi, max_images=max_images, lookback_days=20)

    if not signals:
        # Fallback: no recent S1 data → return near-zero risk
        logger.warning("No recent S1 data — returning minimal risk.")
        return {
            "flood_probability_pct": 0.0,
            "rain_probability_pct": 0.0,
            "expected_rain_7d_mm": 0.0,
            "risk_category": "LOW",
            "trend_slope": 0.0,
            "at_risk_area_km2": 0.0,
            "at_risk_pop": 0.0,
            "historical_signals": [],
            "bias_breakdown": {"elevation_bias_pct": 0.0, "rainfall_bias_pct": 0.0,
                               "proximity_bias_pct": 0.0, "soil_bias_pct": 0.0,
                               "regression_contrib_pct": 0.0},
            "forecast_zones_geojson": {"type": "FeatureCollection", "features": []},
        }

    flood_fracs = [s["flood_frac"] for s in signals]
    rain_vals   = [s["rain_mm"]   for s in signals]

    # ── OLS on per-image flood fractions ─────────────────────────────────────
    slope_f, intercept_f = _ols_slope_intercept(flood_fracs)
    slope_r, intercept_r = _ols_slope_intercept(rain_vals)

    n = len(signals)
    projected_flood_frac = max(0.0, intercept_f + slope_f * (n + 1))
    projected_rain_day   = max(0.0, intercept_r + slope_r * (n + 1))
    projected_rain_7d    = projected_rain_day * 7.0

    # ── GEE bias corrections (all use real current-date windows) ─────────────
    logger.info("Computing GEE bias corrections...")
    biases = _compute_biases(roi)

    hist_rain_mean = sum(rain_vals) / len(rain_vals) if rain_vals else 1.0
    rain_anomaly   = max(0.0, (projected_rain_day - hist_rain_mean) / max(RAIN_NORM_MM, hist_rain_mean))
    bias_total = (
        W_ELEV  * biases["bias_elevation"] +
        W_RAIN  * min(1.0, rain_anomaly) +
        W_PROX  * biases["bias_proximity"] +
        W_SOIL  * biases["bias_soil"]
    )

    # ── Final probability ─────────────────────────────────────────────────────
    p_regression = projected_flood_frac * 50.0
    p_bias       = bias_total * 100.0
    flood_prob   = round(min(100.0, max(0.0, p_regression + p_bias)), 1)

    # Rain probability: fraction of passes that had rain + trend
    rainy_passes  = sum(1 for r in rain_vals if r > 2.0)
    rain_base_pct = (rainy_passes / len(rain_vals)) * 60.0
    rain_trend_pct = min(40.0, rain_anomaly * 40.0)
    rain_prob     = round(min(100.0, rain_base_pct + rain_trend_pct), 1)

    def _cat(p):
        return "CRITICAL" if p >= 75 else "HIGH" if p >= 50 else "MODERATE" if p >= 25 else "LOW"

    at_risk_frac     = flood_prob / 100.0
    at_risk_area_km2 = round(aoi_area_km2 * at_risk_frac * 0.35, 2)
    at_risk_pop      = round(total_population * at_risk_frac * 0.25, 0)

    logger.info(f"Forecast: flood={flood_prob}% ({_cat(flood_prob)}), rain={rain_prob}%, 7d_rain={projected_rain_7d:.1f}mm")

    logger.info("Building forecast zone GeoJSON...")
    zones = _build_forecast_raster(roi, flood_prob)

    return {
        "flood_probability_pct":  flood_prob,
        "rain_probability_pct":   rain_prob,
        "expected_rain_7d_mm":    round(projected_rain_7d, 1),
        "risk_category":          _cat(flood_prob),
        "trend_slope":            round(slope_f, 5),
        "at_risk_area_km2":       at_risk_area_km2,
        "at_risk_pop":            at_risk_pop,
        "historical_signals":     signals,
        "bias_breakdown": {
            "elevation_bias_pct":      round(W_ELEV  * biases["bias_elevation"] * 100, 1),
            "rainfall_bias_pct":       round(W_RAIN  * min(1.0, rain_anomaly)   * 100, 1),
            "proximity_bias_pct":      round(W_PROX  * biases["bias_proximity"] * 100, 1),
            "soil_bias_pct":           round(W_SOIL  * biases["bias_soil"]      * 100, 1),
            "regression_contrib_pct":  round(p_regression, 1),
        },
        "forecast_zones_geojson": zones,
    }

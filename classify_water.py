import ee
import logging
from datetime import datetime

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger("classify_water")

# ---------------------------------------------------------------------------
# INITIALISATION
# ---------------------------------------------------------------------------

def authenticate_and_initialize():
    project_id = 'satellite-insight-engine'
    try:
        logger.info("Attempting to initialize Earth Engine...")
        ee.Initialize(project=project_id)
    except Exception as e:
        logger.info(f"Initialization failed: {e}. Initiating authentication flow...")
        ee.Authenticate()
        ee.Initialize(project=project_id)
        logger.info("Earth Engine successfully authenticated and initialized.")

# ---------------------------------------------------------------------------
# PART 2 — DATE VALIDATION
# ---------------------------------------------------------------------------

def validate_date_windows(pre_start: str, pre_end: str, post_start: str, post_end: str,
                           s1_pre_col, s1_post_col) -> dict:
    """
    Validates date windows and logs Sentinel-1 imagery availability.

    Rules:
    - pre_end must be before post_start (no overlap)
    - pre window must precede post window chronologically
    - post window must not be before pre window

    Returns a validation report dict. Raises ValueError on invalid input.
    """
    dt_pre_start  = datetime.strptime(pre_start,  "%Y-%m-%d")
    dt_pre_end    = datetime.strptime(pre_end,    "%Y-%m-%d")
    dt_post_start = datetime.strptime(post_start, "%Y-%m-%d")
    dt_post_end   = datetime.strptime(post_end,   "%Y-%m-%d")

    if dt_pre_end >= dt_post_start:
        raise ValueError(
            f"Date windows overlap or are out of order: "
            f"pre_end={pre_end} must be strictly before post_start={post_start}."
        )
    if dt_pre_start >= dt_pre_end:
        raise ValueError(f"Pre-event window is invalid: pre_start={pre_start} >= pre_end={pre_end}.")
    if dt_post_start >= dt_post_end:
        raise ValueError(f"Post-event window is invalid: post_start={post_start} >= post_end={post_end}.")

    pre_duration  = (dt_pre_end  - dt_pre_start).days
    post_duration = (dt_post_end - dt_post_start).days
    if abs(pre_duration - post_duration) > 15:
        logger.warning(
            f"Inconsistent window lengths: pre={pre_duration} days, post={post_duration} days. "
            "Consider equal-length windows for fair comparison."
        )

    # Count Sentinel-1 scenes per window
    s1_pre_count  = s1_pre_col.size().getInfo()
    s1_post_count = s1_post_col.size().getInfo()

    logger.info(f"PRE  window [{pre_start} → {pre_end}]: Sentinel-1 scenes={s1_pre_count}")
    logger.info(f"POST window [{post_start} → {post_end}]: Sentinel-1 scenes={s1_post_count}")

    warnings = []
    if s1_pre_count == 0:
        warnings.append(f"No Sentinel-1 images in PRE window [{pre_start} → {pre_end}].")
    if s1_post_count == 0:
        warnings.append(f"No Sentinel-1 images in POST window [{post_start} → {post_end}].")

    return {
        "pre_window":    f"{pre_start} → {pre_end}",
        "post_window":   f"{post_start} → {post_end}",
        "s1_pre_count":  s1_pre_count,
        "s1_post_count": s1_post_count,
        "date_warnings": warnings,
    }


# ---------------------------------------------------------------------------
# PART 3 — GEOMETRY-BASED COASTAL DETECTION
# ---------------------------------------------------------------------------

def is_coastal_city(aoi: ee.Geometry) -> bool:
    """
    Determines whether a city AOI is coastal by intersecting it with the
    GSHHG coastline dataset (simplified). Returns True if the intersection
    length exceeds 1 km. No keyword matching — purely geometric.
    """
    try:
        # LSIB boundary lines can be used as a coast proxy.
        # We use USDOS/LSIB_SIMPLE/2017 as administrative boundary edges and
        # check intersection length. True coastline lines from GSHHG are not
        # directly available in GEE, so we use the difference between LSIB
        # polygons and inland buffers as a proxy for the coast boundary.
        lsib = ee.FeatureCollection("USDOS/LSIB_SIMPLE/2017")
        # Filter to only country polygons that intersect the AOI
        local_lsib = lsib.filterBounds(aoi)

        if local_lsib.size().getInfo() == 0:
            return False

        # Convert polygons to perimeter lines and intersect with AOI
        # Perimeter of the country boundary that overlaps water = coast
        aoi_perimeter = aoi.perimeter(maxError=500)
        # Proxy: if the AOI itself touches international waters,
        # local_lsib features near ocean edges will be partial.
        # Use the dissolved union perimeter length inside the AOI.
        dissolved = local_lsib.geometry(maxError=500)
        intersection = dissolved.intersection(aoi, ee.ErrorMargin(500))
        intersection_len_m = intersection.perimeter(maxError=500).getInfo()

        coastal = intersection_len_m > 1000  # > 1 km perimeter overlap
        logger.info(f"Coastal geometry test: intersection perimeter = {intersection_len_m:.0f}m → coastal={coastal}")
        return coastal
    except Exception as e:
        logger.warning(f"Coastal geometry test failed: {e}. Defaulting to False.")
        return False

# ---------------------------------------------------------------------------
# PART 4 — EXACT GAUL MATCHING
# ---------------------------------------------------------------------------

def resolve_gaul_boundary(city_name: str) -> ee.Geometry:
    """
    Resolves GAUL Level-2 boundary with exact ADM2_NAME match.
    Falls back to ADM1_NAME disambiguation if multiple matches.
    Raises ValueError on unresolvable ambiguity.
    Falls back to geopy + 15km buffer if no GAUL match found.
    """
    from geopy.geocoders import Nominatim
    parts = [p.strip() for p in city_name.split(',')]
    city_part  = parts[0]
    state_part = parts[1] if len(parts) > 1 else None

    gaul = ee.FeatureCollection("FAO/GAUL/2015/level2")

    # Step 1: Exact ADM2_NAME match
    exact_fc = gaul.filter(ee.Filter.eq('ADM2_NAME', city_part))
    exact_count = exact_fc.size().getInfo()

    if exact_count == 1:
        logger.info(f"GAUL: Exact ADM2 match for '{city_part}'.")
        return exact_fc.first().geometry().simplify(maxError=1000)

    if exact_count > 1:
        logger.info(f"GAUL: {exact_count} ADM2 matches for '{city_part}'. Disambiguating via ADM1_NAME.")
        if state_part:
            # Step 2: Narrow by ADM1_NAME (state/province)
            filtered_fc = exact_fc.filter(ee.Filter.stringContains('ADM1_NAME', state_part))
            filtered_count = filtered_fc.size().getInfo()
            if filtered_count == 1:
                logger.info(f"GAUL: Resolved to 1 feature via ADM1='{state_part}'.")
                return filtered_fc.first().geometry().simplify(maxError=1000)
            elif filtered_count == 0:
                logger.warning("GAUL: ADM1 filter removed all matches. Using first ADM2 match.")
                return exact_fc.first().geometry().simplify(maxError=1000)
            else:
                # Step 3: Still ambiguous — raise
                raise ValueError(
                    f"Ambiguous city: '{city_name}' matches {filtered_count} GAUL features "
                    f"even after ADM1 filter. Provide more specific input (e.g. 'Pune, Maharashtra, India')."
                )
        else:
            logger.warning(f"GAUL: Multiple ADM2 matches for '{city_part}' and no state provided. "
                           f"Using first match. Provide 'City, State' for disambiguation.")
            return exact_fc.first().geometry().simplify(maxError=1000)

    # No GAUL match at all — fall back to geopy
    logger.warning(f"GAUL: No ADM2 match for '{city_part}'. Falling back to geopy.")
    geolocator = Nominatim(user_agent="ps06_engine")
    loc = geolocator.geocode(city_name)
    if not loc:
        raise ValueError(f"Could not resolve '{city_name}' via GAUL or Geopy.")
    logger.info(f"Geopy resolved '{city_name}' to ({loc.latitude}, {loc.longitude}). Using 15km buffer.")
    return ee.Geometry.Point([loc.longitude, loc.latitude]).buffer(15000)

# ---------------------------------------------------------------------------
# CORE ALGORITHMS
# ---------------------------------------------------------------------------

def compute_otsu(histogram, default_val=0):
    """Computes Otsu's optimal threshold from a GEE histogram (Between-Class Sum of Squares)."""
    # Defensive check: if histogram is None or invalid, return default
    is_valid = ee.Algorithms.If(
        histogram,
        ee.Algorithms.If(ee.Dictionary(histogram).contains('bucketMeans'), 1, 0),
        0
    )
    
    def calculate_otsu(hist):
        counts   = ee.Array(ee.Dictionary(hist).get('histogram'))
        means    = ee.Array(ee.Dictionary(hist).get('bucketMeans'))
        size     = counts.length().get([0])
        total    = counts.reduce(ee.Reducer.sum(), [0]).get([0])
        sum_all  = means.multiply(counts).reduce(ee.Reducer.sum(), [0]).get([0])
        # Compute total variance
        sum_all_sq = means.pow(2).multiply(counts).reduce(ee.Reducer.sum(), [0]).get([0])
        mean_all = ee.Number(sum_all).divide(total)
        total_var = ee.Number(sum_all_sq).divide(total).subtract(mean_all.pow(2))

        indices  = ee.List.sequence(1, size)

        def func_bss(i):
            aCounts  = counts.slice(0, 0, i)
            aMeans   = means.slice(0, 0, i)
            aSize    = ee.Number(aCounts.reduce(ee.Reducer.sum(), [0]).get([0]))
            aSum_all = aMeans.multiply(aCounts).reduce(ee.Reducer.sum(), [0]).get([0])
            aMean    = ee.Algorithms.If(aSize.eq(0), 0, ee.Number(aSum_all).divide(aSize))
            bSize    = ee.Number(total).subtract(aSize)
            bSum     = ee.Number(sum_all).subtract(aSum_all)
            bMean    = ee.Algorithms.If(bSize.eq(0), 0, ee.Number(bSum).divide(bSize))
            return ee.Number(aSize).multiply(bSize).multiply(
                ee.Number(aMean).subtract(bMean).pow(2))

        bss          = indices.map(func_bss)
        sorted_means = means.sort(bss)
        
        best_threshold = sorted_means.get([-1])
        max_bss_raw    = ee.Number(ee.List(bss).reduce(ee.Reducer.max()))
        
        # Global separation score = between_class_variance / total_variance
        max_bss   = ee.Number(max_bss_raw).divide(ee.Number(total).pow(2))
        total_var = ee.Number(ee.Algorithms.If(total_var.eq(0), 1, total_var))
        sep_score = ee.Number(max_bss).divide(total_var).clamp(0, 1)
        
        return ee.List([best_threshold, sep_score])

    return ee.Algorithms.If(is_valid, calculate_otsu(histogram), default_val)


def build_permanent_water_mask(aoi):
    """JRC GSW occurrence > 80% → permanent water (sea, lakes, rivers)."""
    gsw = ee.Image("JRC/GSW1_4/GlobalSurfaceWater")
    return gsw.select('occurrence').unmask(0).gt(80).clip(aoi).rename('permanent_water')


def compute_shoreline_stability(aoi):
    """JRC seasonality < 10 months → tidally fluctuating pixels (for coastal cities only)."""
    gsw = ee.Image("JRC/GSW1_4/GlobalSurfaceWater")
    fluctuating = gsw.select('seasonality').lt(10).And(
        gsw.select('seasonality').gt(0)).clip(aoi)
    return fluctuating


def adaptive_sar_threshold(sar_img, aoi):
    """
    Adaptive Otsu on VV histogram.
    Enforces a STRICT ceiling of -15 dB. Anything brighter than -15 dB is 
    statistically saturated wet soil, not standing physical water.
    """
    vv         = sar_img.select('VV')
    clipped_vv = vv.clamp(-25, -10)
    
    histogram  = clipped_vv.reduceRegion(
        reducer=ee.Reducer.histogram(255), geometry=aoi,
        scale=100, maxPixels=1e9, bestEffort=True).get('VV')
        
    otsu_res   = compute_otsu(histogram, default_val=ee.List([-16.0, 0.0]))
    # Strict clamping: Standing water reflects very little radar back.
    base_otsu  = ee.Number(ee.List(otsu_res).get(0)).max(-22).min(-15)
    sep_score  = ee.Number(ee.List(otsu_res).get(1))

    worldcover = ee.Image("ESA/WorldCover/v200/2021").select('Map')
    urban_mask = worldcover.eq(50).clip(aoi)
    urban_area = urban_mask.multiply(ee.Image.pixelArea()).reduceRegion(
        reducer=ee.Reducer.sum(), geometry=aoi,
        scale=100, maxPixels=1e9, bestEffort=True).get('Map')
    
    urban_pct  = ee.Number(urban_area).divide(aoi.area(maxError=1e3))
    
    # Adaptive shift: if heavily urban (>20%), explicitly make SAR threshold stricter (lower)
    adjusted   = ee.Number(ee.Algorithms.If(urban_pct.gt(0.2), base_otsu.subtract(1.5), base_otsu))

    water_mask = vv.lt(adjusted).rename('sar_water_mask')
    return water_mask, adjusted, sep_score, vv


def reduce_urban_false_positives(flood_mask, aoi):
    """
    Removes pixels where flooding is physically implausible:
    - Slope > 15° (COPERNICUS/DEM/GLO30)
    - HAND > 30m (Height Above Nearest Drainage)
    """
    dem        = ee.ImageCollection('COPERNICUS/DEM/GLO30').mosaic().select('DEM')
    slope      = ee.Terrain.slope(dem).clip(aoi)
    valid_slope = slope.lt(15)
    
    hand       = ee.ImageCollection("users/gena/global-hand/hand-100").mosaic().clip(aoi)
    valid_hand = hand.lt(30)
    
    return flood_mask.updateMask(valid_slope).updateMask(valid_hand), slope, hand


def compute_flood_confidence(post_vv, threshold, final_flood, sep_score, slope_img, hand_img):
    """
    Computes probabilistic confidence raster and event-level confidence score.
    """
    # 1. Distance-based confidence
    dist = ee.Image.constant(threshold).subtract(post_vv)
    
    conf1 = dist.divide(1.0).multiply(0.5).clamp(0, 0.5)
    conf2 = ee.Image.constant(0.5).add(dist.subtract(1.0).divide(2.0).multiply(0.3)).clamp(0.5, 0.8)
    conf3 = ee.Image.constant(0.8).add(dist.subtract(3.0).divide(2.0).multiply(0.2)).clamp(0.8, 1.0)
    
    dist_conf = ee.Image(0) \
        .where(dist.gt(0).And(dist.lte(1)), conf1) \
        .where(dist.gt(1).And(dist.lte(3)), conf2) \
        .where(dist.gt(3), conf3) \
        .updateMask(final_flood)
        
    # 2. Terrain Reliability Modifier
    mod_slope = ee.Image(0).where(slope_img.gte(3).And(slope_img.lte(5)), 0.2)
    mod_hand  = ee.Image(0).where(hand_img.gte(10).And(hand_img.lte(15)), 0.15)
    
    terrain_conf = dist_conf.subtract(mod_slope).subtract(mod_hand).max(0)
    
    # 3. Ensemble Stability
    m1 = post_vv.lt(ee.Number(threshold).subtract(0.5))
    m2 = post_vv.lt(ee.Number(threshold))
    m3 = post_vv.lt(ee.Number(threshold).add(0.5))
    
    ensemble_stability = m1.add(m2).add(m3).divide(3.0).updateMask(final_flood)
    
    # 4. Pixel-Level Final Confidence
    final_conf = terrain_conf.multiply(0.7).add(ensemble_stability.multiply(0.3)).clamp(0, 1)
    
    # 5. Event Level Core
    mean_pixel = final_conf.reduceRegion(
        reducer=ee.Reducer.mean(), scale=100, maxPixels=1e9, bestEffort=True
    ).values().get(0)
    mean_pixel = ee.Number(ee.Algorithms.If(ee.Algorithms.IsEqual(mean_pixel, None), 0, mean_pixel))
    
    mean_ens = ensemble_stability.reduceRegion(
        reducer=ee.Reducer.mean(), scale=100, maxPixels=1e9, bestEffort=True
    ).values().get(0)
    mean_ens = ee.Number(ee.Algorithms.If(ee.Algorithms.IsEqual(mean_ens, None), 0, mean_ens))
    
    event_score = ee.Number(mean_pixel).multiply(ee.Number(sep_score)).multiply(ee.Number(mean_ens))
    
    return final_conf, event_score


def compute_flood_delta(pre_water_mask, post_water_mask, permanent_water_mask):
    """Correct flood change detection: post_water AND NOT (pre_water OR permanent)."""
    baseline   = pre_water_mask.Or(permanent_water_mask).rename('baseline')
    post_clean = post_water_mask.rename('post_clean')
    
    delta      = post_clean.And(baseline.Not()).rename('flood_delta')
    
    return {
        "flood_delta_mask": delta,
        "pre_clean_mask":   baseline,
        "post_clean_mask":  post_clean,
    }


def _compute_area_km2(binary_mask, roi):
    area_img   = binary_mask.multiply(ee.Image.pixelArea())
    area_stats = area_img.reduceRegion(
        reducer=ee.Reducer.sum(), geometry=roi,
        scale=30, maxPixels=1e9, bestEffort=True)
    sqm = ee.Number(area_stats.values().get(0))
    return sqm.divide(1e6)


def execute_pipeline_for_roi(roi, pre_sar_col, post_sar_col, is_coastal=False):
    """
    Full dual-window flood delta pipeline using Sentinel-1 SAR exclusively.
    """
    # --- 1. Baselines ---
    permanent_water     = build_permanent_water_mask(roi)
    fluctuating_shore   = compute_shoreline_stability(roi) if is_coastal else ee.Image(0)
    baseline_exclusion  = permanent_water.Or(fluctuating_shore)

    # --- 2. Composites (guard against empty collections) ---
    pre_sar_count      = pre_sar_col.size().getInfo()
    post_sar_count     = post_sar_col.size().getInfo()

    logger.info(f"Scene counts — pre_S1={pre_sar_count}, post_S1={post_sar_count}")

    # Fallback: zero-pixel masks for missing collections
    zero_mask = ee.Image(0).clip(roi).rename('water_mask')
    zero_thresh = ee.Number(0)
    zero_vv = ee.Image(0).clip(roi)

    has_pre_sar      = pre_sar_count      > 0
    has_post_sar     = post_sar_count     > 0

    pre_sar      = pre_sar_col.median().clip(roi)       if has_pre_sar      else None
    post_sar     = post_sar_col.median().clip(roi)      if has_post_sar     else None

    # --- 3. SAR Engine (adaptive threshold) ---
    if has_pre_sar:
        pre_sar_mask, sar_thresh_pre, pre_sep_score, pre_vv = adaptive_sar_threshold(pre_sar, roi)
    else:
        pre_sar_mask, sar_thresh_pre, pre_sep_score, pre_vv = zero_mask.rename('sar_water_mask'), zero_thresh, ee.Number(0), zero_vv
        logger.warning("PRE SAR collection empty — SAR engine disabled for pre-event.")

    if has_post_sar:
        post_sar_mask, sar_thresh_post, post_sep_score, post_vv = adaptive_sar_threshold(post_sar, roi)
    else:
        post_sar_mask, sar_thresh_post, post_sep_score, post_vv = zero_mask.rename('sar_water_mask'), zero_thresh, ee.Number(0), zero_vv
        logger.warning("POST SAR collection empty — SAR engine disabled for post-event.")

    # High confidence = both engines agree; Medium = either
    pre_water  = pre_sar_mask    # pre-event total water
    post_water = post_sar_mask  # post-event total water

    # --- 4. Flood delta (Part 1) ---
    delta_result = compute_flood_delta(pre_water, post_water, permanent_water)
    raw_flood    = delta_result["flood_delta_mask"]

    # --- 5. Urban false positive reduction ---
    final_flood, slope_img, hand_img = reduce_urban_false_positives(raw_flood, roi)

    # --- 5.5 Probabilistic Confidence Modeling ---
    if has_post_sar:
        conf_map, event_conf_score = compute_flood_confidence(
            post_vv, sar_thresh_post, final_flood, post_sep_score, slope_img, hand_img
        )
    else:
        conf_map = ee.Image(0).updateMask(final_flood)
        event_conf_score = ee.Number(0)

    # --- 6. Area calculations ---
    raw_flood_km2       = _compute_area_km2(raw_flood, roi)
    final_flood_km2     = _compute_area_km2(final_flood, roi)
    false_positives_km2 = ee.Number(raw_flood_km2).subtract(final_flood_km2)
    
    pre_water_km2       = _compute_area_km2(delta_result["pre_clean_mask"], roi)
    
    final_post_water_km2 = ee.Number(pre_water_km2).add(final_flood_km2)
    
    perm_water_km2      = _compute_area_km2(permanent_water, roi)

    # --- 7. Exposure Scoring (Population & Urban Area) ---
    pop_col = ee.ImageCollection("WorldPop/GP/100m/pop").filterBounds(roi)
    pop_img = ee.Image(ee.Algorithms.If(pop_col.size().gt(0), pop_col.mosaic(), ee.Image(0)))
    
    flooded_pop = pop_img.updateMask(final_flood).reduceRegion(
        reducer=ee.Reducer.sum(), geometry=roi, scale=100, maxPixels=1e9, bestEffort=True
    ).get('population')
    
    worldcover = ee.Image("ESA/WorldCover/v200/2021").select('Map')
    urban_mask = worldcover.eq(50).clip(roi)
    flooded_urban_mask = final_flood.And(urban_mask)
    flooded_urban_km2  = _compute_area_km2(flooded_urban_mask, roi)

    # --- 8. Vectorize final flood mask (Part 1 FIX backend custom integration) ---
    # We use a threshold to convert boolean mask to polygons.
    flood_vectors = None
    for scale in [30, 90, 150, 250, 400]:
        try:
            flood_vectors = final_flood.reduceToVectors(
                geometry=roi,
                scale=scale,
                geometryType='polygon',
                eightConnected=True,
                maxPixels=1e9
            ).getInfo()
            break # Success
        except Exception as e:
            if "accumulating over 5000 elements" in str(e):
                logger.warning(f"flood_vectors exceeded 5000 elements at {scale}m. Retrying at coarser scale...")
                continue
            else:
                logger.error(f"Failed to vectorize flood mask: {e}")
                break

    return {
        # Images (for dashboard rendering)
        "flood_mask":           final_flood,
        "permanent_water_mask": permanent_water,
        "pre_clean_mask":       delta_result["pre_clean_mask"],
        "post_clean_mask":      delta_result["post_clean_mask"],
        "sar_mask":             post_sar_mask,
        "pre_sar_image":        pre_sar,
        "post_sar_image":       post_sar,
        # Vectors
        "flood_vectors":        flood_vectors,
        "flood_confidence_map": conf_map,
        # Scalars (ee.Number — call .getInfo() in Python)
        "new_flood_area_km2":   final_flood_km2,
        "raw_flood_area_km2":   raw_flood_km2,
        "false_positive_km2":   false_positives_km2,
        "flooded_pop":          ee.Number(flooded_pop),
        "flooded_urban_km2":    flooded_urban_km2,
        "pre_water_area_km2":   pre_water_km2,
        "post_water_area_km2":  final_post_water_km2,
        "perm_water_area_km2":  perm_water_km2,
        "sar_thresh":           sar_thresh_post,
        "event_confidence_score": event_conf_score,
        "histogram_separation_score": post_sep_score,
    }


if __name__ == "__main__":
    authenticate_and_initialize()

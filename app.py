import streamlit as st
import geemap.foliumap as geemap
import ee
from datetime import date
from classify_water import (
    resolve_gaul_boundary,
    is_coastal_city,
    validate_date_windows,
    execute_pipeline_for_roi,
)

st.set_page_config(layout="wide", page_title="Satellite Climate Intelligence Engine (PS-06)")

# ---------------------------------------------------------------------------
# EARTH ENGINE INIT
# ---------------------------------------------------------------------------
@st.cache_resource
def init_ee():
    try:
        ee.Initialize(project='satellite-insight-engine')
        return True
    except Exception:
        try:
            ee.Authenticate()
            ee.Initialize(project='satellite-insight-engine')
            return True
        except Exception as e:
            st.error(f"Failed to initialize Earth Engine: {e}")
            return False

ee_initialized = init_ee()

# ---------------------------------------------------------------------------
# SIDEBAR — INPUTS
# ---------------------------------------------------------------------------
st.sidebar.title("🛰️ PS-06 Engine Controls")
city_name = st.sidebar.text_input("Target City / Region", value="Pune, India",
                                   help="Format: 'City, State' for disambiguation (e.g. 'Pune, Maharashtra')")

st.sidebar.markdown("---")
st.sidebar.subheader("Pre-Event Window")
col_p1, col_p2 = st.sidebar.columns(2)
pre_start  = col_p1.date_input("Start",  value=date(2024, 4, 1),  key="pre_start")
pre_end    = col_p2.date_input("End",    value=date(2024, 5, 31), key="pre_end")

st.sidebar.subheader("Post-Event Window")
col_q1, col_q2 = st.sidebar.columns(2)
post_start = col_q1.date_input("Start",  value=date(2024, 7, 1),  key="post_start")
post_end   = col_q2.date_input("End",    value=date(2024, 8, 31), key="post_end")

st.sidebar.markdown("---")
st.sidebar.subheader("Layer Toggles")
show_boundary     = st.sidebar.checkbox("🟢 Admin Boundary",           value=True)
show_perm_water   = st.sidebar.checkbox("🌊 Permanent Water (JRC)",    value=True)
show_pre_water    = st.sidebar.checkbox("🔵 Pre-Event Water",          value=False)
show_post_water   = st.sidebar.checkbox("🟠 Post-Event Water",         value=False)
show_flood_only   = st.sidebar.checkbox("🔴 New Flood Only (Delta)",   value=True)
show_sar_only     = st.sidebar.checkbox("📡 SAR Detections",           value=False)
show_confidence   = st.sidebar.checkbox("🟡 Confidence Heatmap",       value=False)

run = st.sidebar.button("▶️ RUN DETECTION PIPELINE", use_container_width=True, type="primary")

# ---------------------------------------------------------------------------
# MAIN LAYOUT
# ---------------------------------------------------------------------------
st.title("🛰️ Satellite Climate Intelligence Engine — PS-06")
st.caption("Dual-Window Flood Delta · Permanent Water Correction · Adaptive Thresholds · Geometry Coastal Detection")

if 'results' not in st.session_state:
    st.session_state.results = None

if run:
    if not ee_initialized:
        st.error("Earth Engine not initialized. Cannot run pipeline.")
    else:
        with st.spinner(f"Running full corrected pipeline for **{city_name}**..."):
            warnings = []

            # STEP 1 — Resolve boundary (exact GAUL match)
            try:
                roi = resolve_gaul_boundary(city_name)
            except ValueError as e:
                st.error(f"Boundary error: {e}")
                st.stop()

            # Centroid for map centering
            centroid    = roi.centroid(maxError=100).coordinates().getInfo()
            lon, lat    = centroid[0], centroid[1]

            # STEP 2 — Geometry-based coastal detection
            is_coastal  = is_coastal_city(roi)

            # STEP 3 — Build Sentinel-1 collections
            def make_s1(start, end):
                return (ee.ImageCollection('COPERNICUS/S1_GRD')
                        .filterBounds(roi).filterDate(str(start), str(end))
                        .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))
                        .filter(ee.Filter.eq('instrumentMode', 'IW')))

            s1_pre  = make_s1(pre_start,  pre_end)
            s1_post = make_s1(post_start, post_end)

            # STEP 4 — Date validation
            try:
                date_report = validate_date_windows(
                    str(pre_start), str(pre_end),
                    str(post_start), str(post_end),
                    s1_pre, s1_post
                )
                warnings.extend(date_report.get("date_warnings", []))
            except ValueError as e:
                st.error(f"Date validation failed: {e}")
                st.stop()

            # STEP 5 — Run SAR-only pipeline
            res = execute_pipeline_for_roi(
                roi,
                s1_pre, s1_post,
                is_coastal=is_coastal
            )

            # STEP 6 — Extract scalars
            roi_area_km2       = roi.area(maxError=1e3).divide(1e6).getInfo()
            new_flood_km2      = res["new_flood_area_km2"].getInfo()
            pre_water_km2      = res["pre_water_area_km2"].getInfo()
            post_water_km2     = res["post_water_area_km2"].getInfo()
            perm_water_km2     = res["perm_water_area_km2"].getInfo()
            sar_thresh         = res["sar_thresh"].getInfo()
            flood_pct          = round((new_flood_km2 / roi_area_km2) * 100, 2) if roi_area_km2 > 0 else 0

            # STEP 7 — Confidence from heatmap
            event_conf = round(res["event_confidence_score"].getInfo() or 0.0, 3)
            conf_category = "HIGH" if event_conf >= 0.04 else ("MEDIUM" if event_conf >= 0.015 else "LOW")

            # STEP 8 — PART 6 Sanity rule: 30% hard warning
            if flood_pct > 30:
                warnings.append(
                    f"⚠️ HARD WARNING: New flood area = {flood_pct:.1f}% of AOI. "
                    f"This exceeds the 30% physical plausibility threshold. "
                    f"Inspect date windows, image availability, and SAR threshold."
                )

            # STEP 9 — Store structured result
            st.session_state.results = {
                "city":                  city_name,
                "roi":                   roi,
                "lat":                   lat,
                "lon":                   lon,
                "is_coastal":            is_coastal,
                "aoi_area_km2":          round(roi_area_km2, 3),
                "pre_water_area_km2":    round(pre_water_km2, 3),
                "post_water_area_km2":   round(post_water_km2, 3),
                "new_flood_area_km2":    round(new_flood_km2, 3),
                "permanent_water_area_km2": round(perm_water_km2, 3),
                "flood_percentage":      flood_pct,
                "date_pre_window":       f"{pre_start} → {pre_end}",
                "date_post_window":      f"{post_start} → {post_end}",
                "sar_threshold":         round(sar_thresh, 2),
                "confidence_score_numeric": event_conf,
                "confidence_category":   conf_category,
                "model_warnings":        warnings,
                "masks":                 res,
                "date_report":           date_report,
            }
        st.success(f"Pipeline complete for **{city_name}**.")

results = st.session_state.results

if results:
    # --- WARNINGS ---
    for w in results["model_warnings"]:
        st.warning(w)

    # --- METRICS ---
    st.markdown("### 📊 Detection Summary")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("🔴 New Flood Area",       f"{results['new_flood_area_km2']:.3f} km²")
    c2.metric("🔵 Pre-Event Water",      f"{results['pre_water_area_km2']:.3f} km²")
    c3.metric("🟠 Post-Event Water",     f"{results['post_water_area_km2']:.3f} km²")
    c4.metric("🌊 Permanent Water",      f"{results['permanent_water_area_km2']:.3f} km²")
    c5.metric("📐 AOI Area",             f"{results['aoi_area_km2']:.2f} km²")

    c6, c7, c8, c9 = st.columns(4)
    c6.metric("📈 Flood Delta %",        f"{results['flood_percentage']:.2f}%")
    c7.metric("📡 SAR Threshold (dB)",   f"{results['sar_threshold']:.2f}")
    c8.metric("🧠 Confidence Score",     f"{results['confidence_score_numeric']:.3f}")
    c9.metric("🏷️ Confidence Category", results['confidence_category'])

    # Date report
    dr = results["date_report"]
    with st.expander("📅 Date Window Report"):
        st.markdown(f"""
| Window | S1 Scenes |
|---|---|
| **Pre-Event** `{dr['pre_window']}` | {dr['s1_pre_count']} |
| **Post-Event** `{dr['post_window']}` | {dr['s1_post_count']} |
""")

    # --- MAP ---
    st.markdown("---")
    st.markdown("### 🌍 Multi-Spectral Intelligence Map")
    Map  = geemap.Map(center=[results['lat'], results['lon']], zoom=11, plugin_Fullscreen=True)
    masks = results['masks']
    roi_geom = results['roi']

    if show_boundary:
        Map.addLayer(roi_geom,                          {'color': '00FF00'},                        'Admin Boundary', opacity=0.4)
    if show_perm_water:
        Map.addLayer(masks["permanent_water_mask"].selfMask(), {'palette': ['1a6bdb']},             'Permanent Water (JRC)')
    if show_pre_water:
        Map.addLayer(masks["pre_clean_mask"].selfMask(),      {'palette': ['ADD8E6']},              'Pre-Event Water')
    if show_post_water:
        Map.addLayer(masks["post_clean_mask"].selfMask(),     {'palette': ['FFA500']},              'Post-Event Water')
    if show_sar_only:
        Map.addLayer(masks["sar_mask"].selfMask(),            {'palette': ['FF8C00']},              'SAR Detections')
    if show_confidence:
        Map.addLayer(masks["confidence_mask"], {'min': 0, 'max': 2, 'palette': ['white','yellow','red']}, 'Confidence Heatmap')
    if show_flood_only:
        Map.addLayer(masks["flood_mask"].selfMask(),          {'palette': ['FF0000']},              'New Flood (Delta Only)')

    Map.to_streamlit(height=600)

    # --- STRUCTURED JSON OUTPUT (PART 5) ---
    st.markdown("---")
    st.markdown("### 📋 Structured Output")
    output_json = {
        "city":                          results["city"],
        "aoi_area_km2":                  results["aoi_area_km2"],
        "pre_water_area_km2":            results["pre_water_area_km2"],
        "post_water_area_km2":           results["post_water_area_km2"],
        "new_flood_area_km2":            results["new_flood_area_km2"],
        "flood_percentage":              results["flood_percentage"],
        "permanent_water_area_km2":      results["permanent_water_area_km2"],
        "date_pre_window":               results["date_pre_window"],
        "date_post_window":              results["date_post_window"],
        "sar_threshold":                 results["sar_threshold"],
        "confidence_score_numeric":      results["confidence_score_numeric"],
        "confidence_category":           results["confidence_category"],
        "is_coastal":                    results["is_coastal"],
        "model_warnings":                results["model_warnings"],
    }
    st.json(output_json)

else:
    st.info("Enter a city name, set Pre-Event and Post-Event windows, then press ▶ RUN DETECTION PIPELINE.")
    if not ee_initialized:
        st.error("Google Earth Engine not initialized.")

st.markdown("---")
st.caption("PS-06 · Dual-Window Flood Delta · JRC + Sentinel-1 + GAUL · No hardcoded cities")

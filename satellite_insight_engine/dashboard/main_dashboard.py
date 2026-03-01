import streamlit as st
import importlib
from datetime import datetime

# Import modular components
import satellite_insight_engine.dashboard.components.map_component as map_ui
import satellite_insight_engine.dashboard.components.metrics_panel as metrics_ui

from satellite_insight_engine.main_pipeline import EnterpriseInsightEngine

def init_session_state():
    if 'pipeline_results' not in st.session_state:
        st.session_state.pipeline_results = None
    if 'target_location' not in st.session_state:
        st.session_state.target_location = "Pune, India"


def load_custom_css():
    st.markdown("""
        <style>
            .block-container { padding-top: 2rem; padding-bottom: 2rem; }
            .stMetricValue { font-size: 2rem !important; font-weight: 700 !important; color: #1E88E5; }
        </style>
    """, unsafe_allow_html=True)

def main():
    st.set_page_config(layout="wide", page_title="PS-06 Insight Engine", page_icon="🛰️")
    load_custom_css()
    init_session_state()
    
    st.title("🛰️ Satellite Insight Engine (PS-06)")
    st.markdown("### Enterprise Climate Risk Intelligence Dashboard")
    
    # 1. Global Navigation & Location Controller
    with st.sidebar:
        st.header("Search Parameters")
        
        target_location = st.text_input("Enter Target City / Region:", value=st.session_state.target_location)
        
        st.markdown("---")
        st.header("Engine Configuration")
        show_optical = st.checkbox("Toggle Optical Mask (Engine 1)", value=True)
        show_sar = st.checkbox("Toggle SAR Mask (Engine 2)", value=True)
        show_fused = st.checkbox("Toggle Fused Final Mask", value=True)
        
        st.markdown("---")
        if st.button("RUN PREDICTIVE PIPELINE", use_container_width=True, type="primary"):
            with st.spinner(f"Executing Multi-Sensor Intelligence Pipeline for {target_location}..."):
                st.session_state.target_location = target_location
                engine = EnterpriseInsightEngine()
                # Run the pipeline for recent dates
                results = engine.execute_intelligence_pipeline(
                    target_location=target_location,
                    date_before="2024-05-01",
                    date_after="2024-08-01"
                )
                st.session_state.pipeline_results = results
            st.success("Analysis Complete.")
            
    # 2. Main Workspace Layout
    results = st.session_state.pipeline_results
    
    if results and results.get("status") == "SUCCESS":
        exposure_data = results.get("exposure", {})
        forecast_data = results.get("forecast", {})
        metrics_ui.render_metrics_panel(exposure_data, forecast_data, results.get("detected_flood_km2", 0.0), results.get("warnings", []))
    else:
        st.info("Pipeline not yet executed. Input parameters and run the engine.")
    
    st.markdown("---")
    
    # Render the interactive Map Frame
    map_ui.render_map_component(
        location_name=st.session_state.target_location,
        show_optical=show_optical,
        show_sar=show_sar,
        show_fused=show_fused,
        pipeline_results=results
    )

if __name__ == "__main__":
    main()

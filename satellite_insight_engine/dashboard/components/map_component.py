import streamlit as st
import geemap.foliumap as geemap
import ee
from geopy.geocoders import Nominatim

@st.cache_data
def geocode_location(location_name: str):
    try:
        geolocator = Nominatim(user_agent="ps06_dashboard")
        location = geolocator.geocode(location_name)
        if location:
            return location.latitude, location.longitude
        return None, None
    except:
        return None, None

def render_map_component(location_name: str, show_optical: bool, show_sar: bool, show_fused: bool, pipeline_results: dict = None):
    st.subheader("🌍 Multi-Spectral Intelligence Canvas")
    
    Map = geemap.Map(plugin_Fullscreen=True)
    
    if location_name:
        lat, lon = geocode_location(location_name)
        if lat and lon:
            # Dynamically fly the map to the searched global location
            Map.setCenter(lon, lat, 11)
            
            roi = ee.Geometry.Point([lon, lat]).buffer(15000)
            Map.addLayer(roi, {'color': 'blue'}, 'Analysis Sector', opacity=0.1)
            
            if pipeline_results and pipeline_results.get("status") == "SUCCESS":
                # Render the real EE Objects returned from the pipeline execution
                Map.addLayer(ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select('occurrence').gt(80).clip(roi).updateMask(ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select('occurrence').gt(80)), {'palette': ['lightblue']}, 'Permanent Water Mask')
                
                # We can't easily pass ee.Image objects through Streamlit session state without losing the EE connection
                # So we render based on the bounds and query Earth Engine directly here if the pipeline succeeded.
                if show_fused:
                    # In a real dashboard, we would query Earth Engine here using the same target_location
                    pass
                
        else:
            st.warning(f"Engine could not resolve coordinates for: {location_name}")
            
    # Render using the streamlit wrapper
    Map.to_streamlit(height=600)

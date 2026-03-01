import ee
import logging
from geopy.geocoders import Nominatim
from datetime import datetime

logger = logging.getLogger("GEEIngestor")

class DynamicIngestor:
    def __init__(self, project_id: str = 'satellite-insight-engine'):
        self.project_id = project_id
        self.geolocator = Nominatim(user_agent="satellite_insight_engine")
        self._initialize_ee()

    def _initialize_ee(self):
        try:
            ee.Initialize(project=self.project_id)
        except Exception:
            try:
                ee.Authenticate()
                ee.Initialize(project=self.project_id)
            except Exception as e:
                logger.error(f"Failed to initialize Earth Engine: {e}")

    def resolve_administrative_boundary(self, city_name: str) -> ee.Geometry:
        """
        Dynamically geocodes a location name into an exact administrative boundary.
        Falls back to a geocoded point buffer if GAUL Level 2 boundary is not found.
        """
        try:
            base_name = city_name.split(',')[0].strip()
            gaul = ee.FeatureCollection("FAO/GAUL/2015/level2")
            city_feature = gaul.filter(ee.Filter.stringContains('ADM2_NAME', base_name))
            
            if city_feature.size().getInfo() > 0:
                logger.info(f"Resolved exact administrative boundary for '{city_name}' via GEE GAUL.")
                # Simplify directly — DO NOT call landmass.geometry() which dissolves
                # all global country polygons into a 3.9M-edge mesh
                poly = city_feature.first().geometry().simplify(maxError=1000)
                return poly
            
            # Fallback to geopy and a simple circle buffer
            location = self.geolocator.geocode(city_name)
            if not location:
                raise ValueError(f"Could not resolve location: {city_name}")
                
            lat, lon = location.latitude, location.longitude
            logger.info(f"Resolved '{city_name}' to ({lat}, {lon}) via Geopy. Using 15km logical buffer.")
            return ee.Geometry.Point([lon, lat]).buffer(15000)
            
        except Exception as e:
            logger.error(f"Boundary resolution error: {e}")
            raise

    def remove_open_ocean(self, aoi_polygon: ee.Geometry) -> ee.Geometry:
        """
        Remove polygons classified as open ocean using global landmass datasets.
        Only applied when explicitly requested (not by default due to edge-count cost).
        """
        try:
            # Use a filter-based approach instead of dissolving entire landmass
            # to avoid the 2M-edge GEE limit
            landmass = ee.FeatureCollection("USDOS/LSIB_SIMPLE/2017")
            clipped = landmass.filterBounds(aoi_polygon).union(ee.ErrorMargin(100))
            land_poly = aoi_polygon.intersection(clipped.geometry(), ee.ErrorMargin(100))
            return land_poly.simplify(maxError=1000)
        except Exception as e:
            logger.error(f"Failed to remove open ocean from AOI: {e}")
            return aoi_polygon

    def fetch_sar_imagery(self, roi: ee.Geometry, start_date: str, end_date: str) -> ee.Image:
        """
        Fetches Sentinel-1 (SAR) median composite for the given ROI and dates.
        """
        s1 = ee.ImageCollection('COPERNICUS/S1_GRD') \
               .filterBounds(roi) \
               .filterDate(start_date, end_date) \
               .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV')) \
               .filter(ee.Filter.eq('instrumentMode', 'IW'))
               
        return s1.median().clip(roi)

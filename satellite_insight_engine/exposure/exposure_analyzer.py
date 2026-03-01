import osmnx as ox
import geopandas as gpd
from shapely.geometry import Polygon
import logging

logger = logging.getLogger("ExposureAnalyzer")

class ExposureAnalyzer:
    def __init__(self):
        # Configure osmnx to reduce console spam
        ox.settings.log_console = False
        ox.settings.use_cache = True

    def calculate_exposure(self, flood_polygon: Polygon) -> dict:
        """
        Dynamically fetches OSM roads and buildings within the flooded bounding box,
        intersects them with the precise flood polygon, and computes exposure metrics.
        """
        try:
            # We first need to geodataframe-ify the single polygon to use GeoPandas intersections
            flood_gdf = gpd.GeoDataFrame(index=[0], crs='epsg:4326', geometry=[flood_polygon])
            
            # Fetch OSM data for the exact bounding box of the flood
            logger.info("Fetching OpenStreetMap infrastructure data...")
            
            # Retrieve Buildings (Polygon/MultiPolygon features)
            try:
                # 'building' tag is the universal identifier in OSM
                buildings = ox.features_from_polygon(flood_polygon, tags={'building': True})
            except Exception as e:
                logger.warning(f"No buildings found or error in OSM fetch: {e}")
                buildings = gpd.GeoDataFrame()

            # Retrieve Roads (LineString features)
            try:
                # 'highway' tag covers roads, paths, etc.
                roads = ox.features_from_polygon(flood_polygon, tags={'highway': True})
            except Exception as e:
                logger.warning(f"No roads found or error in OSM fetch: {e}")
                roads = gpd.GeoDataFrame()
            
            # Initialize metrics
            flooded_buildings_count = 0
            flooded_roads_meters = 0.0

            # 1. Intersect Buildings
            if not buildings.empty:
                # Find all buildings that physically intersect the flood water
                flooded_buildings = gpd.sjoin(buildings, flood_gdf, how="inner", predicate="intersects")
                flooded_buildings_count = len(flooded_buildings)

            # 2. Intersect Roads
            if not roads.empty:
                # Clip the roads to precisely the flood polygon to calculate exact submerged length
                # Note: clipping is more precise than sjoin for lines because we only want submerged length
                flooded_roads = gpd.clip(roads, flood_polygon)
                
                # We need to project to a local CRS to get accurate meter calculations instead of degrees.
                # Assuming the user is running epsg 4326, we apply a blanket projection to EPSG:3857 for rough meters
                if not flooded_roads.empty:
                    flooded_roads_proj = flooded_roads.to_crs(epsg=3857)
                    flooded_roads_meters = flooded_roads_proj.geometry.length.sum()

            flooded_roads_km = flooded_roads_meters / 1000.0

            return {
                "flooded_buildings_count": int(flooded_buildings_count),
                "flooded_roads_km": round(float(flooded_roads_km), 2),
                "status": "SUCCESS"
            }
            
        except Exception as e:
            logger.error(f"Exposure Analytics failed: {e}")
            return {
                "flooded_buildings_count": 0,
                "flooded_roads_km": 0.0,
                "status": f"FAILED: {str(e)}"
            }

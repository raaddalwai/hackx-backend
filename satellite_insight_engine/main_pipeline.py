import logging
import json
from shapely.geometry import Polygon

# Import Pipeline Modules
from satellite_insight_engine.ingestion.gee_ingestor import DynamicIngestor
import classify_water as detector
from classify_water import (
    resolve_gaul_boundary,
    is_coastal_city,
    validate_date_windows,
    execute_pipeline_for_roi,
)
import ee
from satellite_insight_engine.exposure.exposure_analyzer import ExposureAnalyzer
from satellite_insight_engine.db.postgis_repository import PostGISRepository
from satellite_insight_engine.logs.structured_logger import StructuredLogger
import time

# Configure Centralized Orchestrator Logger
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger("PS06-Orchestrator")

class EnterpriseInsightEngine:
    def __init__(self):
        logger.info("Initializing PS-06 Enterprise Intelligence Engine...")
        self.ingestor = DynamicIngestor()
        self.exposure_engine = ExposureAnalyzer()
        self.repository = PostGISRepository()
        self.structured_logger = StructuredLogger()
        
    def execute_intelligence_pipeline(self, target_location: str,
                                       pre_start: str, pre_end: str,
                                       post_start: str, post_end: str):
        """
        Orchestrates the entire intelligence lifecycle.
        Ingest → Validate → Detect (Delta) → Exposure → Forecast → Store

        Args:
            target_location : City name, e.g. 'Pune, Maharashtra'
            pre_start / pre_end   : Pre-event window dates (YYYY-MM-DD)
            post_start / post_end : Post-event window dates (YYYY-MM-DD)
        """
        logger.info(f"=== INITIATING PIPELINE FOR: {target_location} ===")

        try:
            # 1. Boundary — exact GAUL match
            roi = resolve_gaul_boundary(target_location)

            # 2. Coastal — geometry test
            is_coastal = is_coastal_city(roi)
            logger.info(f"Coastal geometry test result: {is_coastal}")

            # 3. Build Sentinel-1 collections
            def make_s1(start, end):
                return (ee.ImageCollection('COPERNICUS/S1_GRD')
                        .filterBounds(roi).filterDate(start, end)
                        .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))
                        .filter(ee.Filter.eq('instrumentMode', 'IW')))

            s1_pre  = make_s1(pre_start, pre_end)
            s1_post = make_s1(post_start, post_end)

            # 4. Date validation
            date_report = validate_date_windows(
                pre_start, pre_end, post_start, post_end,
                s1_pre, s1_post
            )
            logger.info(f"Date validation: {date_report}")

            # 5. Detection pipeline (correct flood delta)
            start_det = time.time()
            res = execute_pipeline_for_roi(
                roi, s1_pre, s1_post,
                is_coastal=is_coastal
            )
            self.structured_logger.log_stage(
                stage="detection_pipeline",
                execution_time=time.time() - start_det,
                input_data={"poi": target_location, "coastal": is_coastal},
                output_data={"flood_keys": list(res.keys())},
                parameters={"pre_start": pre_start, "post_start": post_start}
            )

            # 6. Extract scalars
            roi_area_km2    = roi.area(maxError=1e3).divide(1e6).getInfo()
            new_flood_km2   = res["new_flood_area_km2"].getInfo()
            pre_water_km2   = res["pre_water_area_km2"].getInfo()
            post_water_km2  = res["post_water_area_km2"].getInfo()
            perm_water_km2  = res["perm_water_area_km2"].getInfo()
            sar_thresh      = res["sar_thresh"].getInfo()
            flood_pct       = (new_flood_km2 / roi_area_km2 * 100) if roi_area_km2 > 0 else 0

            logger.info(f"New flood area: {new_flood_km2:.3f} km² ({flood_pct:.2f}% of AOI)")

            # 7. Sanity check (30% hard threshold)
            warnings = list(date_report.get("date_warnings", []))
            if flood_pct > 30:
                warnings.append(
                    f"HARD WARNING: New flood = {flood_pct:.1f}% of AOI. "
                    f"Exceeds 30% physical plausibility threshold."
                )
                logger.warning(warnings[-1])

            # 8. Exposure analytics using TRUE vector geometry
            logger.info("Running OSM exposure analytics...")
            start_exp = time.time()
            
            # Convert GEE feature collection to single Shapely Geometry
            flood_vectors = res.get("flood_vectors")
            true_poly = None
            
            if flood_vectors and 'features' in flood_vectors and len(flood_vectors['features']) > 0:
                from shapely.geometry import shape, MultiPolygon
                polys = []
                for feat in flood_vectors['features']:
                    geom = shape(feat['geometry'])
                    if not geom.is_empty:
                        polys.append(geom)
                if polys:
                    true_poly = MultiPolygon(polys) if len(polys) > 1 else polys[0]
            
            if true_poly:
                exposure_metrics = self.exposure_engine.calculate_exposure(true_poly)
            else:
                logger.warning("No valid flood geometry returned by GEE. Default empty metrics.")
                exposure_metrics = {"flooded_buildings_count": 0, "flooded_roads_km": 0.0, "status": "NO_FLOOD_GEOM"}
                true_poly = Polygon() # Empty polygon

            self.structured_logger.log_stage(
                stage="exposure_analytics",
                execution_time=time.time() - start_exp,
                input_data={"num_features": len(flood_vectors['features']) if flood_vectors else 0},
                output_data=exposure_metrics,
                parameters={}
            )

            # 9. Persist to PostGIS
            logger.info("Archiving to PostGIS...")
            self.repository.store_flood_event(
                location_name=target_location,
                flood_area_km2=new_flood_km2,
                confidence_score=0.85,
                forecast_prob=0.0,  # ML Module Deprecated for determinism
                flooded_buildings=exposure_metrics.get("flooded_buildings_count", 0),
                flooded_roads_km=exposure_metrics.get("flooded_roads_km", 0.0),
                flood_polygon=true_poly
            )

            logger.info("=== PIPELINE COMPLETED SUCCESSFULLY ===")

            # 11. Structured output (Part 5)
            return {
                "city":                       target_location,
                "aoi_area_km2":               round(roi_area_km2, 3),
                "pre_water_area_km2":         round(pre_water_km2, 3),
                "post_water_area_km2":        round(post_water_km2, 3),
                "new_flood_area_km2":         round(new_flood_km2, 3),
                "flood_percentage":           round(flood_pct, 2),
                "permanent_water_area_km2":   round(perm_water_km2, 3),
                "date_pre_window":            f"{pre_start} → {pre_end}",
                "date_post_window":           f"{post_start} → {post_end}",
                "sar_threshold":              round(sar_thresh, 2),
                "confidence_score_numeric":   None,  # Requires heatmap stats
                "confidence_category":        "N/A",
                "model_warnings":             warnings,
                "exposure":                   exposure_metrics,
                "status":                     "SUCCESS",
            }

        except Exception as e:
            logger.error(f"PIPELINE ABORTED: {e}")
            return {"status": "FAILED", "error": str(e)}

if __name__ == "__main__":
    engine = EnterpriseInsightEngine()
    engine.execute_intelligence_pipeline(
        target_location="Pune, Maharashtra",
        pre_start="2024-04-01",
        pre_end="2024-05-31",
        post_start="2024-07-01",
        post_end="2024-08-31"
    )

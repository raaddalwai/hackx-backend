import psycopg2
import psycopg2.extras
import logging
from shapely.geometry import Polygon
import uuid
import datetime
import os
import sys

# Import local SQLite manager for fallback
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
from manage_state import setup_database, insert_flood_event

class PostGISRepository:
    def __init__(self, database_url: str = "postgres://username:password@localhost:5432/satellite_engine_db"):
        self.database_url = database_url
        # Ensure SQLite fallback is ready
        try:
            setup_database()
        except Exception as e:
            logger.error(f"Fallback SQLite setup failed: {e}")

    def _get_connection(self):
        try:
            return psycopg2.connect(self.database_url)
        except Exception as e:
            logger.error(f"Failed to connect to PostGIS: {e}")
            return None

    def store_flood_event(self, location_name: str, flood_area_km2: float, confidence_score: float, 
                          forecast_prob: float, flooded_buildings: int, flooded_roads_km: float, 
                          flood_polygon: Polygon = None):
        """
        Stores the comprehensive predictive and exposure analytics directly into PostGIS.
        If PostGIS fails, falls back to local SQLite database.
        """
        conn = self._get_connection()
        
        # Determine risk level based on forecasting + current flooded area
        risk_level = "LOW"
        if flood_area_km2 > 50 or forecast_prob > 0.7:
            risk_level = "SEVERE"
        elif flood_area_km2 > 10 or forecast_prob > 0.4:
            risk_level = "MODERATE"

        timestamp_iso = datetime.datetime.utcnow().isoformat()
        
        if not conn:
            logger.warning("PostGIS connection unavailable. Falling back to SQLite.")
            try:
                insert_flood_event(location_name, "N/A", timestamp_iso, 0.0, flood_area_km2)
            except Exception as e:
                logger.error(f"Fallback SQLite insertion failed: {e}")
            return

        try:
            cursor = conn.cursor()
            
            # WKT (Well Known Text) representation of the Shapely polygon for PostGIS
            geom_wkt = flood_polygon.wkt if flood_polygon else "POLYGON EMPTY"
            
            # Determine risk level based on forecasting + current flooded area
            risk_level = "LOW"
            if flood_area_km2 > 50 or forecast_prob > 0.7:
                risk_level = "SEVERE"
            elif flood_area_km2 > 10 or forecast_prob > 0.4:
                risk_level = "MODERATE"

            query = """
            INSERT INTO risk_state (
                id, timestamp, region, flood_area_km2, risk_level, confidence, 
                forecast_prob_5d, exposed_buildings, exposed_roads_km, geom
            ) VALUES (
                %s, %s, %s, %s, %s, %s, %s, %s, %s, ST_GeomFromText(%s, 4326)
            )
            """
            
            event_id = str(uuid.uuid4())
            timestamp = datetime.datetime.utcnow().isoformat()
            
            cursor.execute(query, (
                event_id, timestamp, location_name, flood_area_km2, risk_level, confidence_score,
                forecast_prob, flooded_buildings, flooded_roads_km, geom_wkt
            ))
            
            conn.commit()
            logger.info(f"Successfully stored massive {risk_level} flood event in PostGIS for {location_name}")
            
        except Exception as e:
            logger.error(f"Database insertion failed: {e}. Falling back to SQLite.")
            if conn:
                conn.rollback()
            try:
                insert_flood_event(location_name, "N/A", timestamp_iso, 0.0, flood_area_km2)
            except Exception as inner_e:
                logger.error(f"Fallback SQLite insertion failed: {inner_e}")
        finally:
            if conn:
                cursor.close()
                conn.close()

    def get_history(self, location_name: str, limit: int = 10):
        # We try to get from DB, if it fails, return empty
        conn = self._get_connection()
        if not conn:
            return []
            
        try:
            cursor = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
            query = """
            SELECT timestamp, risk_level, flood_area_km2, confidence
            FROM risk_state
            WHERE region = %s
            ORDER BY timestamp DESC
            LIMIT %s
            """
            cursor.execute(query, (location_name, limit))
            res = cursor.fetchall()
            return [
                {
                    "district": location_name,
                    "timestamp": r["timestamp"],
                    "risk_level": r["risk_level"],
                    "flood_area_km2": float(r["flood_area_km2"]),
                    "confidence_score": float(r["confidence"])
                } for r in res
            ]
        except Exception as e:
            logger.error(f"Failed to query PostGIS: {e}")
            return []
        finally:
            if conn:
                cursor.close()
                conn.close()

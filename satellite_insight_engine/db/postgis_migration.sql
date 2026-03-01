-- Step 6: PostGIS Migration Script
-- Run this script against your PostgreSQL database to architect the PS-06 Risk State framework.

-- Enable the PostGIS extension if not already enabled. This grants access to Geometry types.
CREATE EXTENSION IF NOT EXISTS postgis;

-- Replace existing SQLite table with production-grade Risk State store. 
-- Schema defines strict geometry rules mapped to EPSG:4326.
CREATE TABLE risk_state (
    id UUID PRIMARY KEY,
    timestamp TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    region TEXT NOT NULL,
    flood_area_km2 FLOAT NOT NULL,
    risk_level TEXT NOT NULL,
    confidence FLOAT,
    geom GEOMETRY(POLYGON, 4326)
);

-- Optimize geographical database searches with spatial indexing (fast intersection tests)
CREATE INDEX idx_risk_state_geom ON risk_state USING GIST(geom);
-- Index commonly searched tabular values for faster API dashboard fetching
CREATE INDEX idx_risk_state_region ON risk_state(region);
CREATE INDEX idx_risk_state_timestamp ON risk_state(timestamp);

-- Example Insertion simulating the "Double Engine" output.
INSERT INTO risk_state (id, timestamp, region, flood_area_km2, risk_level, confidence, geom)
VALUES (
    gen_random_uuid(),
    '2024-08-15 12:00:00',
    'Mumbai',
    118.13,
    'HIGH',
    0.85,
    ST_GeomFromText('POLYGON((72.8 19.0, 72.9 19.0, 72.9 19.1, 72.8 19.1, 72.8 19.0))', 4326)
);

-- Example querying spatial deltas and historical summaries
SELECT region, 
       SUM(flood_area_km2) as total_area_mapped,
       AVG(confidence) as avg_model_confidence
FROM risk_state 
WHERE timestamp >= CURRENT_DATE - INTERVAL '30 days'
  AND risk_level = 'HIGH'
GROUP BY region;

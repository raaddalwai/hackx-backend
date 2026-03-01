import os
import math
import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling
from datetime import datetime, timedelta
import geopandas as gpd
from shapely.geometry import shape, Polygon
from sklearn.metrics import precision_score, recall_score, f1_score
from scipy.stats import pearsonr
import logging

# Configure logger
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("AdvancedEvaluator")

def validate_temporal_alignment(satellite_timestamp: datetime, ground_truth_timestamp: datetime) -> float:
    """
    Ensures time difference < 48 hours.
    Returns alignment_score (0-1).
    """
    time_diff = abs((satellite_timestamp - ground_truth_timestamp).total_seconds())
    hours_diff = time_diff / 3600.0
    
    if hours_diff > 48:
        logger.warning(f"Temporal Alignment Warning: Difference is {hours_diff:.2f} hours (> 48h).")
        
    # Score decays from 1.0 (0 hours) to 0.0 (>= 96 hours)
    alignment_score = max(0.0, 1.0 - (hours_diff / 96.0))
    return round(alignment_score, 4)

def align_rasters(reference_raster_path: str, target_raster_path: str, output_aligned_path: str):
    """
    Reproject, resample, and crop target raster to match reference raster exactly.
    """
    with rasterio.open(reference_raster_path) as ref:
        ref_meta = ref.meta.copy()
        ref_crs = ref.crs
        ref_transform = ref.transform
        ref_width = ref.width
        ref_height = ref.height

    with rasterio.open(target_raster_path) as src:
        # Update metadata to match reference
        ref_meta.update({
            "crs": ref_crs,
            "transform": ref_transform,
            "width": ref_width,
            "height": ref_height
        })

        with rasterio.open(output_aligned_path, 'w', **ref_meta) as dst:
            for i in range(1, src.count + 1):
                reproject(
                    source=rasterio.band(src, i),
                    destination=rasterio.band(dst, i),
                    src_transform=src.transform,
                    src_crs=src.crs,
                    dst_transform=ref_transform,
                    dst_crs=ref_crs,
                    resampling=Resampling.nearest
                )
    return output_aligned_path

def compute_shape_complexity(polygon: Polygon) -> float:
    """
    Calculate the Boundary Noise Metric: (perimeter^2) / (4 * pi * area)
    Perfect circle = 1.0. Highly complex/noisy boundaries >> 1.0.
    """
    if polygon.area == 0:
        return 0.0
    complexity = (polygon.length ** 2) / (4 * np.pi * polygon.area)
    
    if complexity > 50.0:
        logger.warning(f"High boundary complexity detected: {complexity:.2f}. Possible noisy mask.")
        
    return complexity

class FloodForensicsEngine:
    """
    Comprehensive Forensics and Diagnostics Engine for PS-06.
    """
    def __init__(self, ground_truth_raster_path: str):
        with rasterio.open(ground_truth_raster_path) as gt:
            self.gt_mask = gt.read(1) == 1
    
    def _calculate_metrics(self, pred_mask: np.ndarray) -> dict:
        gt_flat = self.gt_mask.flatten()
        pred_flat = pred_mask.flatten()
        
        intersection = np.logical_and(gt_flat, pred_flat).sum()
        union = np.logical_or(gt_flat, pred_flat).sum()
        iou = intersection / union if union > 0 else 0.0
        
        precision = precision_score(gt_flat, pred_flat, zero_division=0)
        recall = recall_score(gt_flat, pred_flat, zero_division=0)
        f1 = f1_score(gt_flat, pred_flat, zero_division=0)
        
        return {
            "IoU": float(iou),
            "Precision": float(precision),
            "Recall": float(recall),
            "F1": float(f1)
        }

    def optimize_sar_threshold(self, sar_backscatter_raster_path: str):
        """
        Sweep thresholds from -20 to -10 dB.
        Return optimal threshold based on max IoU.
        """
        with rasterio.open(sar_backscatter_raster_path) as src:
            db_array = src.read(1)
            
        best_iou = -1.0
        best_thresh = None
        curves = []
        
        for thresh in np.arange(-20.0, -9.5, 0.5):
            pred_mask = db_array < thresh
            metrics = self._calculate_metrics(pred_mask)
            curves.append({"threshold": thresh, **metrics})
            
            if metrics["IoU"] > best_iou:
                best_iou = metrics["IoU"]
                best_thresh = thresh
                
        return {"optimal_threshold_db": best_thresh, "max_iou": best_iou, "performance_curves": curves}

    def compare_engines(self, optical_mask_path: str, sar_mask_path: str, fused_mask_path: str) -> dict:
        """
        Produce a comparison table across Pure Optical, Pure SAR, and Fused engines.
        *Assumes all masks are pre-aligned.*
        """
        results = {}
        paths = {
            "Optical-only": optical_mask_path,
            "SAR-only": sar_mask_path,
            "Fused": fused_mask_path
        }
        
        for name, path in paths.items():
            if not os.path.exists(path):
                results[name] = None
                continue
            with rasterio.open(path) as src:
                pred_mask = src.read(1) == 1
                results[name] = self._calculate_metrics(pred_mask)
                
        return results

    def check_elevation_consistency(self, flood_mask_path: str, dem_raster_path: str) -> dict:
        """
        Flag unrealistic flood elevations using a mapped DEM.
        """
        with rasterio.open(dem_raster_path) as dem_src, rasterio.open(flood_mask_path) as flood_src:
            dem = dem_src.read(1)
            flood_mask = flood_src.read(1) == 1
            
        flooded_elevations = dem[flood_mask]
        if len(flooded_elevations) == 0:
            return {"mean": 0, "max": 0, "percent_above_50m": 0, "plausible": True}
            
        mean_elev = float(np.mean(flooded_elevations))
        max_elev = float(np.max(flooded_elevations))
        percent_above = float(np.sum(flooded_elevations > 50.0) / len(flooded_elevations)) * 100
        
        plausible = True
        if percent_above > 40.0:
            logger.warning("Unrealistic Elevation: Massive flooding detected on high terrain (>50m). Check cloud/shadow occlusion.")
            plausible = False
            
        return {
            "mean": mean_elev,
            "max": max_elev,
            "percent_above_50m": percent_above,
            "plausibility_flag": plausible
        }

def analyze_rainfall_correlation(flood_area_series: list, rainfall_7d_accumulation_series: list) -> dict:
    """
    Compute Pearson correlation between Flood area time series and 7-day rainfall accumulation.
    """
    if len(flood_area_series) != len(rainfall_7d_accumulation_series) or len(flood_area_series) < 2:
        return {"correlation_coefficient": 0.0, "p_value": 1.0, "significant": False}
        
    r, p = pearsonr(flood_area_series, rainfall_7d_accumulation_series)
    
    return {
        "correlation_coefficient": float(r),
        "p_value": float(p),
        "significant": bool(p < 0.05 and r > 0.5)
    }

def build_historical_baseline(historical_monthly_masks: list) -> np.ndarray:
    """
    Build water baseline from same month previous 3 years.
    Returns a strict permanent water mask where pixels were water in ALL historical observations.
    """
    if not historical_monthly_masks:
        return np.array([])
        
    baseline = historical_monthly_masks[0]
    for mask in historical_monthly_masks[1:]:
        baseline = np.logical_and(baseline, mask)
        
    return baseline

def compute_upgraded_confidence(iou: float, elevation_plausibility: bool, rainfall_correlation_r: float, 
                              avg_shape_complexity: float, temporal_alignment_score: float) -> dict:
    """
    Generates updated confidence formula based on all multi-modal metrics.
    confidence_score = 0.4*IoU + 0.2*Temporal + 0.15*ShapeStability + 0.15*Rainfall + 0.1*Elevation
    """
    # Normalize shape complexity (1 is perfect, >50 is bad) -> map to 0-1 score
    shape_score = max(0.0, 1.0 - (avg_shape_complexity / 50.0))
    
    # Normalize rainfall correlation (we want high positive correlation)
    rain_score = max(0.0, rainfall_correlation_r)
    
    # Elevation binary score
    elev_score = 1.0 if elevation_plausibility else 0.0
    
    confidence = (
        (0.40 * iou) +
        (0.20 * temporal_alignment_score) +
        (0.15 * shape_score) +
        (0.15 * rain_score) +
        (0.10 * elev_score)
    )
    
    return {
        "upgraded_confidence_score": round(confidence, 4),
        "components": {
            "iou_contribution": round(0.40 * iou, 4),
            "temporal_contribution": round(0.20 * temporal_alignment_score, 4),
            "shape_contribution": round(0.15 * shape_score, 4),
            "rainfall_contribution": round(0.15 * rain_score, 4),
            "elevation_contribution": round(0.10 * elev_score, 4)
        }
    }

def generate_diagnostic_report(evaluation_results: dict) -> dict:
    """
    Consolidates the output into a JSON-ready strict diagnostic schema.
    """
    report = {
        "audit_timestamp": datetime.utcnow().isoformat(),
        "temporal_alignment": evaluation_results.get("temporal_alignment_score"),
        "engine_comparison": evaluation_results.get("engine_comparison"),
        "threshold_optimization": {
            "optimal_sar_db": evaluation_results.get("optimal_sar_db"),
            "max_achievable_iou": evaluation_results.get("max_sar_iou")
        },
        "elevation_check": evaluation_results.get("elevation_stats"),
        "rainfall_correlation": evaluation_results.get("rainfall_metrics"),
        "shape_complexity": evaluation_results.get("avg_shape_complexity"),
        "overall_confidence": evaluation_results.get("upgraded_confidence")
    }
    return report

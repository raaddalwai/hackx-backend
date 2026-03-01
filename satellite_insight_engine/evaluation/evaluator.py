import geopandas as gpd
import rasterio
from rasterio.features import shapes
import numpy as np
from shapely.geometry import shape

def raster_to_polygon(raster_path: str):
    """Converts a binary flood mask (raster) into GeoDataFrame polygons."""
    with rasterio.open(raster_path) as src:
        image = src.read(1)
        transform = src.transform
        mask = image == 1
        
        results = [
            {'properties': {'raster_val': v}, 'geometry': s}
            for i, (s, v)
            in enumerate(shapes(image, mask=mask, transform=transform))
        ]
        
    polygons = [shape(res['geometry']) for res in results]
    gdf = gpd.GeoDataFrame({'geometry': polygons}, crs=src.crs)
    return gdf

def evaluate_flood_prediction(predicted_mask_path: str, ground_truth_path: str) -> dict:
    """
    Computes precision, recall, IoU, and F1 score against a real ground truth dataset.
    Args:
        predicted_mask_path: Path to the generated raster tif flood mask.
        ground_truth_path: Path to Copernicus/UNOSAT GeoJSON/Shapefile.
    Returns:
        Structured evaluation mapping dict.
    """
    # 1. Load predicted mask and convert to polygon
    pred_gdf = raster_to_polygon(predicted_mask_path)
    
    # 2. Load ground truth
    gt_gdf = gpd.read_file(ground_truth_path)
    
    # 3. CRS Reprojection unification
    if pred_gdf.crs != gt_gdf.crs:
        pred_gdf = pred_gdf.to_crs(gt_gdf.crs)
        
    # Unary union to get single geometries for fast intersection
    pred_geom = pred_gdf.unary_union
    gt_geom = gt_gdf.unary_union
    
    # 4. Compute Intersections
    intersection_geom = pred_geom.intersection(gt_geom)
    union_geom = pred_geom.union(gt_geom)
    
    intersection_area = intersection_geom.area
    union_area = union_geom.area
    pred_area = pred_geom.area
    gt_area = gt_geom.area
    
    # Metrics Definitions
    # True Positive (TP) = Area correctly predicted as water (Intersection)
    # False Positive (FP) = Area predicted as water but is NOT in Ground Truth
    # False Negative (FN) = Area in Ground Truth not detected by Prediction
    tp = intersection_area
    fp = pred_area - tp
    fn = gt_area - tp
    
    # Calculate Precision, Recall, IoU, F1
    iou = intersection_area / union_area if union_area > 0 else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    # Conversion constant km2 (approx if projected CRS)
    km_modifier = 1e-6
    
    return {
        "IoU": round(iou, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "overestimation_km2": round(fp * km_modifier, 2),
        "underestimation_km2": round(fn * km_modifier, 2)
    }

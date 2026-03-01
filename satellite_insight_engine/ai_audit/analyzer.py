class FloodAccuracyAnalyzer:
    """AI-based Accuracy evaluator handling Deviation Analytics."""
    
    def __init__(self, evaluation_metrics: dict):
        self.metrics = evaluation_metrics
        self.iou = self.metrics.get("IoU", 0.0)
        self.precision = self.metrics.get("precision", 0.0)
        self.recall = self.metrics.get("recall", 0.0)
        self.f1_score = self.metrics.get("f1_score", 0.0)

    def diagnose_error_sources(self) -> dict:
        """Rule-based intelligence returning diagnostic details."""
        likelihood = "Unknown"
        confidence = 0.0
        suggestion = "No adjustment needed."
        severity = "LOW"
        
        # Rule Base Diagnosis
        if self.precision < 0.6 and self.recall > 0.8:
            likelihood = "Otsu threshold too permissive (Overpredicting)"
            suggestion = "Increase threshold or switch logical OR fusion to logical AND."
            confidence = 0.85
            severity = "MEDIUM"
        elif self.precision > 0.8 and self.recall < 0.5:
            likelihood = "Otsu threshold too strict (Underpredicting)"
            suggestion = "Decrease SAR cutoff / Normalize NDWI baseline."
            confidence = 0.80
            severity = "HIGH"
        elif self.iou < 0.4:
            likelihood = "Fusion engine imbalance (Cloud contamination likely)"
            suggestion = "Evaluate SAR-only masks to determine optical cloud occlusion impacts."
            confidence = 0.90
            severity = "HIGH"
            
        return {
            "likely_error_source": likelihood,
            "confidence": confidence,
            "suggested_adjustment": suggestion,
            "severity": severity
        }

def compute_confidence_score(iou: float, precision: float, recall: float, model_stability_score: float) -> dict:
    """
    Scoring Engine providing composite risk reliability metrics.
    confidence_score = 0.4*IoU + 0.2*precision + 0.2*recall + 0.2*stability
    """
    score = (0.4 * iou) + (0.2 * precision) + (0.2 * recall) + (0.2 * model_stability_score)
    
    if score >= 0.8:
        reliability = "HIGH"
    elif score >= 0.5:
        reliability = "MEDIUM"
    else:
        reliability = "LOW"
        
    return {
        "confidence_score": round(score, 4),
        "risk_reliability": reliability
    }

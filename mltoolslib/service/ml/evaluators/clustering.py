from sklearn.metrics import silhouette_score, davies_bouldin_score
from service.ml.evaluators.base_evaluator import BaseEvaluator
from typing import Dict
import numpy as np

class ClusteringEvaluator(BaseEvaluator):
    """
    Avaliador para problemas de clustering (não supervisionados).
    """

    def evaluate(self, X: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
        metrics = {}
        try:
            metrics["silhouette_score"] = silhouette_score(X, labels)
        except Exception:
            metrics["silhouette_score"] = -1

        try:
            metrics["davies_bouldin_score"] = davies_bouldin_score(X, labels)
        except Exception:
            metrics["davies_bouldin_score"] = -1

        return metrics

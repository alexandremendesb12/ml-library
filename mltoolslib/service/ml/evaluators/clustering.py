from typing import Dict
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from mltoolslib.service.ml.evaluators.base_evaluator import BaseEvaluator

class ClusteringEvaluator(BaseEvaluator):
    """
    Avaliador para algoritmos de clustering não supervisionado.
    """

    def evaluate(self, X, labels) -> Dict[str, float]:
        metrics = {}
        try:
            metrics["silhouette"] = silhouette_score(X, labels)
        except Exception:
            metrics["silhouette"] = -1.0
        try:
            metrics["calinski_harabasz"] = calinski_harabasz_score(X, labels)
        except Exception:
            metrics["calinski_harabasz"] = -1.0
        try:
            metrics["davies_bouldin"] = davies_bouldin_score(X, labels)
        except Exception:
            metrics["davies_bouldin"] = -1.0

        return metrics

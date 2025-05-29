from typing import Dict
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    log_loss,
    mean_squared_error,
    r2_score
)

from mltoolslib.service.ml.evaluators.base_evaluator import BaseEvaluator

class DeepLearningEvaluator(BaseEvaluator):
    """
    Avaliador para modelos de Deep Learning (Keras, PyTorch, etc).

    Suporta métricas de classificação (accuracy, f1, recall, etc)
    e métricas de regressão (MSE, R²), detectando com base nos dados.
    """

    def __init__(self, average: str = "macro"):
        self.average = average

    def evaluate(self, y_true, y_pred) -> Dict[str, float]:
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)
        metrics = {}

        # Se vierem probabilidades ou one-hot, faz argmax
        if len(y_pred.shape) > 1 and y_pred.shape[1] > 1:
            try:
                y_pred = np.argmax(y_pred, axis=1)
            except Exception:
                pass

        # Detectar tipo do problema (classificação ou regressão)
        if self._is_classification(y_true):
            try:
                metrics["accuracy"] = accuracy_score(y_true, y_pred)
                metrics["precision"] = precision_score(y_true, y_pred, average=self.average, zero_division=0)
                metrics["recall"] = recall_score(y_true, y_pred, average=self.average, zero_division=0)
                metrics["f1_score"] = f1_score(y_true, y_pred, average=self.average, zero_division=0)
            except Exception:
                pass
            try:
                metrics["log_loss"] = log_loss(y_true, y_pred)
            except Exception:
                metrics["log_loss"] = -1.0
        else:
            try:
                metrics["mse"] = mean_squared_error(y_true, y_pred)
                metrics["r2_score"] = r2_score(y_true, y_pred)
            except Exception:
                pass

        return metrics

    def _is_classification(self, y_true) -> bool:
        """Detecta se o problema é classificação com base nos valores alvo."""
        try:
            return np.issubdtype(np.array(y_true).dtype, np.integer)
        except Exception:
            return False

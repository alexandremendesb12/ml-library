from typing import Dict
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, log_loss
from mltoolslib.service.ml.evaluators.base_evaluator import BaseEvaluator

class ClassificationEvaluator(BaseEvaluator):
    """
    Avaliador para modelos de classificação.
    """

    def __init__(self, average: str = "macro"):
        self.average = average

    def evaluate(self, y_true, y_pred) -> Dict[str, float]:
        metrics = {}

        # Corrige probabilidades para rótulos
        if isinstance(y_pred, np.ndarray) and len(y_pred.shape) > 1:
            try:
                y_pred = np.argmax(y_pred, axis=1)
            except Exception:
                raise ValueError("y_pred está em formato inválido para métricas de classificação.")

        try:
            metrics["accuracy"] = accuracy_score(y_true, y_pred)
            metrics["precision"] = precision_score(y_true, y_pred, average=self.average, zero_division=0)
            metrics["recall"] = recall_score(y_true, y_pred, average=self.average, zero_division=0)
            metrics["f1_score"] = f1_score(y_true, y_pred, average=self.average, zero_division=0)
        except Exception as e:
            raise ValueError(f"Erro ao calcular métricas de classificação: {e}")

        try:
            metrics["log_loss"] = log_loss(y_true, y_pred)
        except:
            metrics["log_loss"] = -1.0

        return metrics

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from mltoolslib.service.ml.evaluators.base_evaluator import BaseEvaluator
from typing import Dict

class ClassificationEvaluator(BaseEvaluator):
    """
    Avaliador para problemas de classificação.
    """

    def evaluate(self, y_true, y_pred) -> Dict[str, float]:
        metrics = {
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
            "recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
            "f1_score": f1_score(y_true, y_pred, average="macro", zero_division=0)
        }

        # Tentativa opcional de calcular ROC AUC
        try:
            metrics["roc_auc"] = roc_auc_score(y_true, y_pred, multi_class='ovr')
        except Exception:
            metrics["roc_auc"] = -1  # Se não for possível calcular (ex: classes únicas)

        return metrics

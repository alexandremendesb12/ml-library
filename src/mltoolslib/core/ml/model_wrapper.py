import numpy as np
import re
import os
import cloudpickle
from sklearn.base import is_classifier, is_regressor
import mlflow.pyfunc

MODEL_TYPE_MAP = {
    "classifier": [
        "classifier", "svc", "logistic", "gradientboostingclassifier", 
        "randomforestclassifier", "decisiontreeclassifier", "xgbclassifier"
    ],
    "regressor": [
        "regressor", "regression", "linearregression", "ridge", "lasso", 
        "randomforestregressor", "gradientboostingregressor", "xgbregressor"
    ],
    "clustering": [
        "kmeans", "cluster", "agglomerative", "dbscan", "birch"
    ],
    "deep_learning": [
        "sequential", "keras", "tensorflow", "torch", "nnmodule"
    ]
}


def infer_model_type_from_name(name: str, type_map: dict) -> str:
    name = name.lower()
    for category, keywords in type_map.items():
        for kw in keywords:
            if re.search(kw, name):
                return category
    return "generic"


class ModelWrapper(mlflow.pyfunc.PythonModel):
    """
    Wrapper universal compatível com mlflow.pyfunc.PythonModel,
    para qualquer modelo de ML/DL.
    """

    def __init__(self, model=None):
        self.model = model

    def predict(self, context, model_input):
        if hasattr(self.model, "predict") and callable(self.model.predict):
            return self.model.predict(model_input)
        elif hasattr(self.model, "__call__"):
            return self.model(model_input)
        raise NotImplementedError("O modelo não possui método de predição reconhecido.")

    def predict_proba(self, X):
        if hasattr(self.model, "predict_proba") and callable(self.model.predict_proba):
            return self.model.predict_proba(X)
        try:
            logits = self.predict(None, X)
            if len(logits.shape) == 1:
                return np.vstack([1 - logits, logits]).T
            return self._softmax(logits)
        except Exception as e:
            raise AttributeError("Modelo não suporta predict_proba ou softmax aplicável.") from e

    def _softmax(self, logits):
        exp = np.exp(logits - np.max(logits, axis=1, keepdims=True))
        return exp / np.sum(exp, axis=1, keepdims=True)

    @property
    def feature_importances_(self):
        if hasattr(self.model, "feature_importances_"):
            return self.model.feature_importances_
        elif hasattr(self.model, "coef_"):
            return np.abs(self.model.coef_).flatten()
        raise AttributeError("Modelo não fornece importâncias de features diretamente.")

    def get_feature_names(self, input_data=None):
        if hasattr(self.model, "feature_names_in_"):
            return self.model.feature_names_in_
        elif input_data is not None and hasattr(input_data, "columns"):
            return input_data.columns
        elif input_data is not None and hasattr(input_data, "shape"):
            return [f"feature_{i}" for i in range(input_data.shape[1])]
        return []

    def get_model_type(self):
        model_name = type(self.model).__name__
        module_name = type(self.model).__module__.lower()

        inferred = infer_model_type_from_name(model_name, MODEL_TYPE_MAP)

        if "tensorflow" in module_name or "keras" in module_name or "torch" in module_name:
            return "deep_learning"

        if inferred == "generic":
            try:
                if is_classifier(self.model):
                    return "classifier"
                elif is_regressor(self.model):
                    return "regressor"
            except Exception:
                pass

        return inferred

    def get_params(self):
        if hasattr(self.model, "get_params"):
            return self.model.get_params()
        return {}

    def save_model(self, path):
        model_file = os.path.join(path, "model.pkl")
        with open(model_file, "wb") as f:
            cloudpickle.dump(self.model, f)

    def load_context(self, context):
        import os
        model_file = os.path.join(context.artifacts["model_path"], "model.pkl")
        with open(model_file, "rb") as f:
            self.model = cloudpickle.load(f)

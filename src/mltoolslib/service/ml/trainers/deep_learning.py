from mltoolslib.core.ml.model_wrapper import ModelWrapper
from mltoolslib.service.ml.evaluators.deep_learning import DeepLearningEvaluator
from mltoolslib.service.ml.trainers.base_trainer import BaseTrainer
from mltoolslib.infra.mlflow.tracker import MlflowTracker
from mltoolslib.core.common.exceptions import PipelineExecutionError

class DeepLearningTrainer(BaseTrainer):
    """Trainer genérico para modelos de deep learning (Keras, PyTorch etc)."""
    def __init__(self, tracker: MlflowTracker, model, evaluator=None, fit_params=None):
        self.tracker = tracker
        self.model = model
        self.evaluator = evaluator or DeepLearningEvaluator()
        self.fit_params = fit_params or {}

    def train(
        self, run_name, X_train, y_train, X_val, y_val,
        input_example=None, X_sample=None, y_sample=None,
        registered_model_name=None
    ):
        try:
            self.tracker.start_run(run_name=run_name)

            self.model.fit(X_train, y_train, **self.fit_params)
            preds = self.model.predict(X_val)

            metrics = self.evaluator.evaluate(y_val, preds)

            if hasattr(self.model, "get_params"):
                wrapper = ModelWrapper(self.model)
                self.tracker.log_params(wrapper.get_params())

            self.tracker.log_metrics(metrics)
            self.tracker.log_model(
                self.model,
                artifact_path="model",
                input_example=input_example,
                X_sample=X_sample,
                y_sample=y_sample,
                registered_model_name=registered_model_name
            )

            self.tracker.end_run()
            return self.model

        except Exception as e:
            self.tracker.end_run()
            raise PipelineExecutionError(f"[DeepLearningTrainer] Erro durante treino: {e}") from e

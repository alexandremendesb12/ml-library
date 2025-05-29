from mltoolslib.core.ml.model_wrapper import ModelWrapper
from mltoolslib.service.ml.evaluators.classification import ClassificationEvaluator
from mltoolslib.service.ml.trainers.base_trainer import BaseTrainer
from mltoolslib.infra.mlflow.tracker import MlflowTracker
from mltoolslib.core.common.exceptions import PipelineExecutionError

class ClassificationTrainer(BaseTrainer):
    def __init__(self, tracker: MlflowTracker, model, evaluator=None):
        self.tracker = tracker
        self.model = model
        self.evaluator = evaluator or ClassificationEvaluator()

    def train(
        self,
        run_name: str,
        X_train, 
        y_train, 
        X_val, 
        y_val,
        input_example=None, 
        X_sample=None, 
        y_sample=None,
        registered_model_name: str = None
    ):
        try:
            self.tracker.start_run(run_name=run_name)

            self.model.fit(X_train, y_train)
            preds = self.model.predict(X_val)

            metrics = self.evaluator.evaluate(y_val, preds)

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
            self.tracker.end_run()  # Garante o fechamento da sessão
            raise PipelineExecutionError(f"[ClassificationTrainer] Erro no treinamento: {e}") from e

from mltoolslib.core.ml.model_wrapper import ModelWrapper
from mltoolslib.service.ml.evaluators.classification import ClassificationEvaluator
from mltoolslib.service.ml.trainers.base_trainer import BaseTrainer
from mltoolslib.infra.mlflow.tracker import MlflowTracker

class ClassificationTrainer(BaseTrainer):
    """
    Trainer genérico para modelos de classificação.
    Aceita qualquer estimador compatível com .fit() e .predict().
    """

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
        y_sample=None
    ):
        self.tracker.start_run(run_name=run_name)

        # Train
        self.model.fit(X_train, y_train)

        # Predict
        preds = self.model.predict(X_val)

        # Avaliação
        metrics = self.evaluator.evaluate(y_val, preds)

        # Log no MLflow
        wrapper = ModelWrapper(self.model)
        self.tracker.log_params(wrapper.get_params())
        self.tracker.log_metrics(metrics)
        self.tracker.log_model(
            self.model, 
            artifact_path="model", 
            input_example=input_example, 
            X_sample=X_sample, 
            y_sample=y_sample
        )

        self.tracker.end_run()

        return self.model

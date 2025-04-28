from sklearn.ensemble import RandomForestClassifier
from service.ml.evaluators.classification import ClassificationEvaluator
from service.ml.trainers.base_trainer import BaseTrainer
from infra.mlflow.tracker import MlflowTracker

class ClassificationTrainer(BaseTrainer):
    """
    Trainer para problemas de classificação supervisionada.
    """

    def __init__(self, tracker: MlflowTracker):
        self.tracker = tracker
        self.evaluator = ClassificationEvaluator()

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

        model = RandomForestClassifier()
        model.fit(X_train, y_train)

        preds = model.predict(X_val)

        # Avaliação
        metrics = self.evaluator.evaluate(y_val, preds)

        # Tracking
        self.tracker.log_params(model.get_params())
        self.tracker.log_metrics(metrics)
        self.tracker.log_model(
            model, 
            artifact_path="model", 
            input_example=input_example, 
            X_sample=X_sample, 
            y_sample=y_sample
        )

        self.tracker.end_run()

        return model

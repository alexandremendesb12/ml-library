from sklearn.linear_model import LinearRegression
from service.ml.evaluators.regression import RegressionEvaluator
from service.ml.trainers.base_trainer import BaseTrainer
from infra.mlflow.tracker import MlflowTracker

class RegressionTrainer(BaseTrainer):
    """
    Trainer para problemas de regressão supervisionada.
    """

    def __init__(self, tracker: MlflowTracker):
        self.tracker = tracker
        self.evaluator = RegressionEvaluator()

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

        model = LinearRegression()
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

from sklearn.cluster import KMeans
from service.ml.evaluators.clustering import ClusteringEvaluator
from service.ml.trainers.base_trainer import BaseTrainer
from infra.mlflow.tracker import MlflowTracker

class ClusteringTrainer(BaseTrainer):
    """
    Trainer para problemas de clustering não supervisionados.
    """

    def __init__(self, tracker: MlflowTracker, n_clusters=3):
        self.tracker = tracker
        self.evaluator = ClusteringEvaluator()
        self.n_clusters = n_clusters

    def train(self, run_name: str, X, y_true=None):
        self.tracker.start_run(run_name=run_name)

        model = KMeans(n_clusters=self.n_clusters)
        model.fit(X)

        preds = model.labels_

        # Avaliação
        metrics = self.evaluator.evaluate(X, preds)

        # Tracking
        self.tracker.log_params({"n_clusters": self.n_clusters})
        self.tracker.log_metrics(metrics)
        self.tracker.log_model(model, artifact_path="model")

        self.tracker.end_run()

        return model

from mltoolslib.core.ml.model_wrapper import ModelWrapper
from mltoolslib.service.ml.trainers.classification import ClassificationTrainer
from mltoolslib.service.ml.trainers.regression import RegressionTrainer
from mltoolslib.service.ml.trainers.clustering import ClusteringTrainer
from mltoolslib.service.ml.trainers.deep_learning import DeepLearningTrainer
from mltoolslib.infra.mlflow.tracker import MlflowTracker

class TrainerFactory:
    """
    Fábrica de Trainers baseada no tipo do modelo fornecido.
    """

    @staticmethod
    def create(model, tracker: MlflowTracker):
        """
        Retorna uma instância de Trainer adequada para o modelo fornecido.

        Args:
            model: Instância do modelo a ser treinado.
            tracker: Instância do MlflowTracker para tracking da run.

        Returns:
            Trainer adequado à tarefa do modelo.
        """
        wrapped = ModelWrapper(model)
        model_type = wrapped.get_model_type().lower()

        # Deep Learning primeiro (Keras, Torch etc)
        if model_type == "deep_learning":
            return DeepLearningTrainer(tracker=tracker, model=model)

        # Classificação tradicional
        elif model_type == "classifier" or hasattr(model, "predict_proba"):
            return ClassificationTrainer(tracker=tracker, model=model)

        # Regressão
        elif model_type == "regressor":
            return RegressionTrainer(tracker=tracker, model=model)

        # Agrupamento
        elif model_type == "clustering":
            return ClusteringTrainer(tracker=tracker, model=model)

        # Fallback seguro: classificador
        else:
            return ClassificationTrainer(tracker=tracker, model=model)

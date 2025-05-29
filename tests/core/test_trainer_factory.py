import pytest
from unittest.mock import MagicMock, patch
from mltoolslib.core.ml.trainer_factory import TrainerFactory
from mltoolslib.service.ml.trainers.classification import ClassificationTrainer
from mltoolslib.service.ml.trainers.regression import RegressionTrainer
from mltoolslib.service.ml.trainers.clustering import ClusteringTrainer
from mltoolslib.service.ml.trainers.deep_learning import DeepLearningTrainer


@pytest.fixture
def dummy_tracker():
    return MagicMock()


@patch("mltoolslib.core.ml.trainer_factory.ModelWrapper")
def test_factory_returns_deep_learning_trainer(mock_wrapper, dummy_tracker):
    mock_wrapper.return_value.get_model_type.return_value = "deep_learning"
    trainer = TrainerFactory.create(model=MagicMock(), tracker=dummy_tracker)
    assert isinstance(trainer, DeepLearningTrainer)


@patch("mltoolslib.core.ml.trainer_factory.ModelWrapper")
def test_factory_returns_classifier_trainer(mock_wrapper, dummy_tracker):
    mock_wrapper.return_value.get_model_type.return_value = "classifier"
    model = MagicMock()
    trainer = TrainerFactory.create(model=model, tracker=dummy_tracker)
    assert isinstance(trainer, ClassificationTrainer)


@patch("mltoolslib.core.ml.trainer_factory.ModelWrapper")
def test_factory_returns_regression_trainer(mock_wrapper, dummy_tracker):
    mock_wrapper.return_value.get_model_type.return_value = "regressor"
    class RegressorModel:
        pass
    trainer = TrainerFactory.create(model=RegressorModel(), tracker=dummy_tracker)
    assert isinstance(trainer, RegressionTrainer)


@patch("mltoolslib.core.ml.trainer_factory.ModelWrapper")
def test_factory_returns_clustering_trainer(mock_wrapper, dummy_tracker):
    mock_wrapper.return_value.get_model_type.return_value = "clustering"
    class ClusteringModel:
        pass
    trainer = TrainerFactory.create(model=ClusteringModel(), tracker=dummy_tracker)
    assert isinstance(trainer, ClusteringTrainer)


@patch("mltoolslib.core.ml.trainer_factory.ModelWrapper")
def test_factory_fallback_to_classifier(mock_wrapper, dummy_tracker):
    mock_wrapper.return_value.get_model_type.return_value = "generic"
    model = MagicMock()
    # Mesmo sem model_type reconhecido, `hasattr(model, "predict_proba")` deve ser tratado
    delattr(model, "predict_proba")
    trainer = TrainerFactory.create(model=model, tracker=dummy_tracker)
    assert isinstance(trainer, ClassificationTrainer)

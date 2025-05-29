import pytest
from unittest.mock import MagicMock, patch
from mltoolslib.service.ml.trainers.classification import ClassificationTrainer
from mltoolslib.service.ml.trainers.regression import RegressionTrainer
from mltoolslib.service.ml.trainers.clustering import ClusteringTrainer
from mltoolslib.service.ml.trainers.deep_learning import DeepLearningTrainer
from mltoolslib.core.common.exceptions import PipelineExecutionError


@pytest.fixture
def mock_tracker():
    tracker = MagicMock()
    tracker.start_run = MagicMock()
    tracker.log_params = MagicMock()
    tracker.log_metrics = MagicMock()
    tracker.log_model = MagicMock()
    tracker.end_run = MagicMock()
    return tracker


@pytest.fixture
def dummy_data():
    return [[1], [2], [3]], [0, 1, 0], [[1], [2]], [0, 1]


# ================================
# ClassificationTrainer
# ================================

def test_classification_trainer_success(mock_tracker, dummy_data):
    X_train, y_train, X_val, y_val = dummy_data
    model = MagicMock()
    model.predict.return_value = [0, 1]

    trainer = ClassificationTrainer(mock_tracker, model)
    result = trainer.train("run", X_train, y_train, X_val, y_val)

    assert result == model
    mock_tracker.end_run.assert_called_once()


def test_classification_trainer_fail_on_fit(mock_tracker, dummy_data):
    X_train, y_train, X_val, y_val = dummy_data
    model = MagicMock()
    model.fit.side_effect = Exception("erro no fit")

    trainer = ClassificationTrainer(mock_tracker, model)

    with pytest.raises(PipelineExecutionError):
        trainer.train("run", X_train, y_train, X_val, y_val)

    mock_tracker.end_run.assert_called_once()


# ================================
# RegressionTrainer
# ================================

def test_regression_trainer_success(mock_tracker, dummy_data):
    X_train, y_train, X_val, y_val = dummy_data
    model = MagicMock()
    model.predict.return_value = [1.0, 2.0]

    trainer = RegressionTrainer(mock_tracker, model)
    result = trainer.train("run", X_train, y_train, X_val, y_val)

    assert result == model
    mock_tracker.end_run.assert_called_once()


def test_regression_trainer_fail_on_predict(mock_tracker, dummy_data):
    X_train, y_train, X_val, y_val = dummy_data
    model = MagicMock()
    model.predict.side_effect = Exception("erro no predict")

    trainer = RegressionTrainer(mock_tracker, model)

    with pytest.raises(PipelineExecutionError):
        trainer.train("run", X_train, y_train, X_val, y_val)

    mock_tracker.end_run.assert_called_once()


# ================================
# ClusteringTrainer
# ================================

def test_clustering_trainer_success(mock_tracker):
    X = [[1], [2], [3]]
    model = MagicMock()
    model.labels_ = [0, 1, 0]

    trainer = ClusteringTrainer(mock_tracker, model)
    result = trainer.train("run", X)

    assert result == model
    mock_tracker.end_run.assert_called_once()


def test_clustering_trainer_fail_on_fit(mock_tracker):
    X = [[1], [2], [3]]
    model = MagicMock()
    model.fit.side_effect = Exception("erro no fit")

    trainer = ClusteringTrainer(mock_tracker, model)

    with pytest.raises(PipelineExecutionError):
        trainer.train("run", X)

    mock_tracker.end_run.assert_called_once()


# ================================
# DeepLearningTrainer
# ================================

@patch("mltoolslib.service.ml.trainers.deep_learning.DeepLearningEvaluator.evaluate", return_value={"acc": 0.9})
def test_deep_learning_trainer_success(mock_eval, mock_tracker, dummy_data):
    X_train, y_train, X_val, y_val = dummy_data
    model = MagicMock()
    model.predict.return_value = [0, 1]

    trainer = DeepLearningTrainer(mock_tracker, model)
    result = trainer.train("run", X_train, y_train, X_val, y_val)

    assert result == model
    mock_tracker.end_run.assert_called_once()
    mock_eval.assert_called_once()


@patch("mltoolslib.service.ml.trainers.deep_learning.DeepLearningEvaluator.evaluate", return_value={"acc": 0.9})
def test_deep_learning_trainer_fail_on_fit(mock_eval, mock_tracker, dummy_data):
    X_train, y_train, X_val, y_val = dummy_data
    model = MagicMock()
    model.fit.side_effect = Exception("erro no fit")

    trainer = DeepLearningTrainer(mock_tracker, model)

    with pytest.raises(PipelineExecutionError):
        trainer.train("run", X_train, y_train, X_val, y_val)

    mock_tracker.end_run.assert_called_once()

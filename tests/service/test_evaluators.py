import numpy as np
import pytest
from sklearn.datasets import make_classification, make_regression, make_blobs

from mltoolslib.service.ml.evaluators.classification import ClassificationEvaluator
from mltoolslib.service.ml.evaluators.regression import RegressionEvaluator
from mltoolslib.service.ml.evaluators.clustering import ClusteringEvaluator
from mltoolslib.service.ml.evaluators.deep_learning import DeepLearningEvaluator
from mltoolslib.core.common.exceptions import PygenBaseException

# -----------------------------------
# ClassificationEvaluator
# -----------------------------------

def test_classification_evaluator_metrics():
    y_true = [0, 1, 1, 0, 1]
    y_pred = [0, 1, 0, 0, 1]

    evaluator = ClassificationEvaluator()
    result = evaluator.evaluate(y_true, y_pred)

    for metric in ["accuracy", "precision", "recall", "f1_score", "log_loss"]:
        assert metric in result

def test_classification_evaluator_invalid_input():
    evaluator = ClassificationEvaluator()
    y_true = [0, 1]
    y_pred = [1]  # diferente tamanho
    with pytest.raises((ValueError, PygenBaseException)):
        evaluator.evaluate(y_true, y_pred)

# -----------------------------------
# RegressionEvaluator
# -----------------------------------

def test_regression_evaluator_metrics():
    y_true = [2.5, 0.0, 2.1, 1.6]
    y_pred = [3.0, -0.1, 2.0, 1.5]

    evaluator = RegressionEvaluator()
    result = evaluator.evaluate(y_true, y_pred)

    for metric in ["rmse", "mae", "r2"]:
        assert metric in result

def test_regression_evaluator_invalid_input():
    evaluator = RegressionEvaluator()
    y_true = [1, 2]
    y_pred = [1]  # mismatch
    with pytest.raises((ValueError, PygenBaseException)):
        evaluator.evaluate(y_true, y_pred)

# -----------------------------------
# ClusteringEvaluator
# -----------------------------------

def test_clustering_evaluator_metrics():
    X, labels = make_blobs(n_samples=50, centers=3, random_state=42)
    evaluator = ClusteringEvaluator()
    result = evaluator.evaluate(X, labels)

    for metric in ["silhouette", "calinski_harabasz", "davies_bouldin"]:
        assert metric in result

def test_clustering_evaluator_invalid_input():
    evaluator = ClusteringEvaluator()
    X = np.random.rand(10, 2)
    labels = [0, 1, 0]  # mismatch

    result = evaluator.evaluate(X, labels)

    assert result["silhouette"] == -1.0
    assert result["calinski_harabasz"] == -1.0
    assert result["davies_bouldin"] == -1.0


# -----------------------------------
# DeepLearningEvaluator (Classification & Regression)
# -----------------------------------

def test_deep_learning_evaluator_classification():
    y_true = [1, 0, 1, 0]
    y_pred_probs = np.array([[0.1, 0.9], [0.8, 0.2], [0.3, 0.7], [0.7, 0.3]])

    evaluator = DeepLearningEvaluator()
    result = evaluator.evaluate(y_true, y_pred_probs)

    for metric in ["accuracy", "precision", "recall", "f1_score", "log_loss"]:
        assert metric in result

def test_deep_learning_evaluator_regression():
    y_true = [2.5, 0.0, 2.1, 1.6]
    y_pred = [3.0, -0.1, 2.0, 1.5]

    evaluator = DeepLearningEvaluator()
    result = evaluator.evaluate(y_true, y_pred)

    for metric in ["mse", "r2_score"]:
        assert metric in result

def test_deep_learning_evaluator_invalid_input():
    evaluator = DeepLearningEvaluator()

    y_true = "invalid"
    y_pred = None

    result = evaluator.evaluate(y_true, y_pred)
    assert isinstance(result, dict)
    assert len(result) == 0 or all(isinstance(v, float) for v in result.values())

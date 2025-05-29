import pytest
import numpy as np
import pandas as pd
from unittest.mock import MagicMock, patch
from mltoolslib.core.ml.model_wrapper import ModelWrapper, infer_model_type_from_name


class DummyModel:
    def predict(self, X):
        return np.array([1, 0])

    def get_params(self):
        return {"param": 1}


def test_predict_with_predict_method():
    model = DummyModel()
    wrapper = ModelWrapper(model)
    result = wrapper.predict(None, [[1], [2]])
    assert np.array_equal(result, np.array([1, 0]))


def test_predict_with_call_method():
    class CallableModel:
        def __call__(self, X):
            return np.array([0, 1])

    wrapper = ModelWrapper(CallableModel())
    result = wrapper.predict(None, [[1], [2]])
    assert np.array_equal(result, np.array([0, 1]))


def test_predict_failure():
    class InvalidModel:
        pass

    wrapper = ModelWrapper(InvalidModel())
    with pytest.raises(NotImplementedError):
        wrapper.predict(None, [[1], [2]])


def test_predict_proba_native():
    class ProbModel:
        def predict_proba(self, X):
            return np.array([[0.3, 0.7], [0.6, 0.4]])

    wrapper = ModelWrapper(ProbModel())
    result = wrapper.predict_proba([[1], [2]])
    assert result.shape == (2, 2)


def test_predict_proba_softmax():
    class LogitsModel:
        def predict(self, X):
            return np.array([[1.0, 2.0], [3.0, 1.0]])

    wrapper = ModelWrapper(LogitsModel())
    result = wrapper.predict_proba([[1], [2]])
    assert result.shape == (2, 2)
    assert np.allclose(result.sum(axis=1), 1.0)


def test_predict_proba_failure():
    wrapper = ModelWrapper(DummyModel())
    with patch.object(wrapper, "predict", side_effect=Exception("fail")):
        with pytest.raises(AttributeError):
            wrapper.predict_proba([[1], [2]])


def test_feature_importances_attribute():
    model = MagicMock()
    model.feature_importances_ = np.array([0.1, 0.9])
    wrapper = ModelWrapper(model)
    assert np.array_equal(wrapper.feature_importances_, [0.1, 0.9])


def test_feature_importances_coef():
    class ModelWithCoef:
        coef_ = np.array([[1.5, 2.5]])

    wrapper = ModelWrapper(ModelWithCoef())
    result = wrapper.feature_importances_
    assert np.array_equal(result, [1.5, 2.5])


def test_feature_importances_failure():
    class ModelWithoutImportances:
        pass

    wrapper = ModelWrapper(ModelWithoutImportances())
    with pytest.raises(AttributeError, match="importâncias"):
        _ = wrapper.feature_importances_


def test_get_feature_names_with_feature_names_in():
    model = MagicMock()
    model.feature_names_in_ = ["f1", "f2"]
    wrapper = ModelWrapper(model)
    assert wrapper.get_feature_names() == ["f1", "f2"]


def test_get_feature_names_from_dataframe():
    df = pd.DataFrame([[1, 2]], columns=["a", "b"])
    wrapper = ModelWrapper(object())
    result = wrapper.get_feature_names(df)
    assert list(result) == ["a", "b"]


def test_get_feature_names_from_shape():
    X = np.array([[1, 2, 3]])
    class ModelWithoutFeatureNames:
        pass

    wrapper = ModelWrapper(ModelWithoutFeatureNames())
    result = wrapper.get_feature_names(X)
    assert result == ["feature_0", "feature_1", "feature_2"]


def test_get_model_type_from_name():
    class RandomForestClassifier:
        pass

    wrapper = ModelWrapper(RandomForestClassifier())
    assert wrapper.get_model_type() in ["classifier", "regressor", "clustering", "deep_learning", "generic"]


def test_get_model_type_with_tensorflow():
    class TFModel:
        __module__ = "tensorflow.keras.models"
        def __class__(self): return self

    wrapper = ModelWrapper(TFModel())
    assert wrapper.get_model_type() == "deep_learning"


def test_get_params_success():
    model = DummyModel()
    wrapper = ModelWrapper(model)
    assert wrapper.get_params() == {"param": 1}


def test_get_params_empty():
    wrapper = ModelWrapper(object())
    assert wrapper.get_params() == {}


@patch("mltoolslib.core.ml.model_wrapper.cloudpickle.dump")
@patch("builtins.open")
@patch("os.path.join", return_value="/tmp/model.pkl")
def test_save_model(mock_join, mock_open, mock_dump):
    wrapper = ModelWrapper(DummyModel())
    wrapper.save_model("/tmp")
    mock_open.assert_called_once()
    mock_dump.assert_called_once()


@patch("mltoolslib.core.ml.model_wrapper.cloudpickle.load", return_value=DummyModel())
@patch("builtins.open")
@patch("os.path.join", return_value="/tmp/model.pkl")
def test_load_context(mock_join, mock_open, mock_load):
    wrapper = ModelWrapper()
    context = MagicMock()
    context.artifacts = {"model_path": "/tmp"}
    wrapper.load_context(context)
    assert isinstance(wrapper.model, DummyModel)

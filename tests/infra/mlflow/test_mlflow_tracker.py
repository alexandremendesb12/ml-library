import pytest
from unittest.mock import patch, MagicMock
from mltoolslib.infra.mlflow.tracker import MlflowTracker
from mltoolslib.core.common.exceptions import MlflowTrackingError
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))

@patch("mltoolslib.infra.mlflow.tracker.set_experiment")
def test_init_success(mock_set_experiment):
    tracker = MlflowTracker("my/experiment")
    assert tracker.experiment_path == "my/experiment"
    mock_set_experiment.assert_called_once_with("my/experiment")


@patch("mltoolslib.infra.mlflow.tracker.set_experiment", side_effect=Exception("fail"))
def test_init_failure(mock_set_experiment):
    with pytest.raises(MlflowTrackingError):
        MlflowTracker("invalid/path")


@patch("mltoolslib.infra.mlflow.tracker.start_run")
def test_start_run_success(mock_start_run):
    mock_run = MagicMock()
    mock_run.info.run_id = "123"
    mock_start_run.return_value = mock_run
    tracker = MlflowTracker("my/experiment")
    run_id = tracker.start_run("my_run")
    assert run_id == "123"
    mock_start_run.assert_called_once_with(run_name="my_run")


@patch("mltoolslib.infra.mlflow.tracker.start_run", side_effect=Exception("run error"))
def test_start_run_failure(mock_start_run):
    tracker = MlflowTracker("my/experiment")
    with pytest.raises(MlflowTrackingError):
        tracker.start_run("fail_run")


@patch("mltoolslib.infra.mlflow.tracker.log_params")
def test_log_params_success(mock_log_params):
    tracker = MlflowTracker("my/experiment")
    tracker.log_params({"param1": 10})
    mock_log_params.assert_called_once_with({"param1": 10})


@patch("mltoolslib.infra.mlflow.tracker.log_params", side_effect=Exception("param error"))
def test_log_params_failure(mock_log_params):
    tracker = MlflowTracker("my/experiment")
    with pytest.raises(MlflowTrackingError):
        tracker.log_params({"param": "fail"})


@patch("mltoolslib.infra.mlflow.tracker.log_metrics")
def test_log_metrics_success(mock_log_metrics):
    tracker = MlflowTracker("my/experiment")
    tracker.log_metrics({"accuracy": 0.95})
    mock_log_metrics.assert_called_once_with({"accuracy": 0.95})


@patch("mltoolslib.infra.mlflow.tracker.log_metrics", side_effect=Exception("metric error"))
def test_log_metrics_failure(mock_log_metrics):
    tracker = MlflowTracker("my/experiment")
    with pytest.raises(MlflowTrackingError):
        tracker.log_metrics({"loss": 1.0})


@patch("mltoolslib.infra.mlflow.tracker.end_run")
def test_end_run_success(mock_end_run):
    tracker = MlflowTracker("my/experiment")
    tracker.end_run()
    mock_end_run.assert_called_once()


@patch("mltoolslib.infra.mlflow.tracker.end_run", side_effect=Exception("end error"))
def test_end_run_failure(mock_end_run):
    tracker = MlflowTracker("my/experiment")
    with pytest.raises(MlflowTrackingError):
        tracker.end_run()

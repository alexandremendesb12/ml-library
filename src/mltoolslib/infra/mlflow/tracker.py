from mlflow import log_params, log_metrics, set_experiment, start_run, end_run
from typing import Any, Dict, Optional
from mltoolslib.core.common.exceptions import MlflowTrackingError
from mltoolslib.service.log.auto_logger import AutoLogMixin


class MlflowTracker(AutoLogMixin):
    """
    Wrapper seguro e padronizado para rastreamento de experimentos via MLflow Tracking API.
    """

    def __init__(self, experiment_name: str):
        super().__init__(name="MlflowTracker", level="DEBUG")
        try:
            set_experiment(experiment_name)
            self.experiment_name = experiment_name
            self.logger.debug(f"Experimento setado para: {experiment_name}")
        except Exception as e:
            self.logger.error(f"Erro ao configurar experimento {experiment_name}: {e}")
            raise MlflowTrackingError(f"Falha ao configurar o experimento: {experiment_name}") from e

    def start_run(self, run_name: Optional[str] = None):
        try:
            run = start_run(run_name=run_name)
            self.logger.debug(f"Run iniciado: {run.info.run_id}")
            return run.info.run_id
        except Exception as e:
            self.logger.error(f"Erro ao iniciar run {run_name}: {e}")
            raise MlflowTrackingError(f"Falha ao iniciar run {run_name}") from e

    def log_params(self, params: Dict[str, Any]):
        try:
            log_params(params)
            self.logger.debug(f"Parâmetros logados: {params}")
        except Exception as e:
            self.logger.error(f"Erro ao logar parâmetros: {e}")
            raise MlflowTrackingError("Falha ao logar múltiplos parâmetros") from e


    def log_metrics(self, metrics: Dict[str, float]):
        try:
            log_metrics(metrics)
            self.logger.debug(f"Métricas logadas: {metrics}")
        except Exception as e:
            self.logger.error(f"Erro ao logar métricas: {e}")
            raise MlflowTrackingError("Falha ao logar múltiplas métricas") from e


    def log_model(self, model, artifact_path: str, input_example: Any = None, X_sample: Any = None, y_sample: Any = None):
        try:
            from mlflow.models.signature import infer_signature
            import mlflow.pyfunc
            import tempfile
            from mltoolslib.core.ml.model_wrapper import ModelWrapper

            signature = None
            if X_sample is not None and y_sample is not None:
                signature = infer_signature(X_sample, model.predict(X_sample))

            wrapper = ModelWrapper(model)

            with tempfile.TemporaryDirectory() as tmp_dir:
                wrapper.save_model(tmp_dir)

                mlflow.pyfunc.log_model(
                    artifact_path=artifact_path,
                    python_model=wrapper,
                    artifacts={"model_path": tmp_dir},
                    input_example=input_example,
                    signature=signature
                )

            self.logger.debug(f"Modelo logado com sucesso em {artifact_path} via wrapper universal")

        except Exception as e:
            self.logger.error(f"Erro ao logar modelo: {e}")
            raise MlflowTrackingError(f"Falha ao logar modelo em {artifact_path}") from e

    def end_run(self):
        try:
            end_run()
            self.logger.debug("Run finalizada")
        except Exception as e:
            self.logger.error(f"Erro ao finalizar run: {e}")
            raise MlflowTrackingError("Falha ao finalizar run") from e

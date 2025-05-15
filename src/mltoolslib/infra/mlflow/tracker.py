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

    def log_model(
        self, model, artifact_path: str,
        input_example: Any = None,
        X_sample: Any = None, y_sample: Any = None,
        registered_model_name: Optional[str] = None
    ):
        try:
            from mlflow.models.signature import infer_signature
            import mlflow.tensorflow
            import mlflow.pyfunc
            import os
            from mltoolslib.core.ml.model_wrapper import ModelWrapper
            import tensorflow as tf

            # Gera a assinatura do modelo
            signature = None
            if X_sample is not None and y_sample is not None:
                signature = infer_signature(X_sample, model.predict(X_sample))

            # Detecta tipo de modelo
            if isinstance(model, tf.keras.Model):
                # Modelo Keras: usar integração oficial
                mlflow.tensorflow.log_model(
                    model,
                    artifact_path=artifact_path,
                    input_example=input_example,
                    signature=signature,
                    registered_model_name=registered_model_name  # <-- Aqui salva no Model Registry
                )
                self.logger.debug(f"Modelo Keras salvo e registrado como '{registered_model_name}'")

            else:
                # Modelos genéricos via pyfunc
                wrapper = ModelWrapper(model)

                persist_path = f"/dbfs/tmp/ml_models/{artifact_path.replace('/', '_')}"
                os.makedirs(persist_path, exist_ok=True)
                wrapper.save_model(persist_path)

                mlflow.pyfunc.log_model(
                    artifact_path=artifact_path,
                    python_model=wrapper,
                    artifacts={"model_path": persist_path},
                    input_example=input_example,
                    signature=signature,
                    registered_model_name=registered_model_name
                )
                self.logger.debug(f"Modelo genérico salvo e registrado como '{registered_model_name}'")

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

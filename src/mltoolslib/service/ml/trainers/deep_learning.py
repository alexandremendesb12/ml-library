from mltoolslib.core.ml.model_wrapper import ModelWrapper
from mltoolslib.service.ml.evaluators.deep_learning import DeepLearningEvaluator
from mltoolslib.service.ml.trainers.base_trainer import BaseTrainer
from mltoolslib.service.ml.trainers.common import (
    plot_confusion_matrix,
    plot_precision_recall_curves
)
from mltoolslib.infra.mlflow.tracker import MlflowTracker
from mltoolslib.core.common.exceptions import PipelineExecutionError
import matplotlib.pyplot as plt
import os
import mlflow

class DeepLearningTrainer(BaseTrainer):
    """Trainer genérico para modelos de deep learning (Keras, PyTorch etc)."""
    def __init__(self, tracker: MlflowTracker, model, evaluator=None, fit_params=None, patience=None):
        self.tracker = tracker
        self.model = model
        self.evaluator = evaluator or DeepLearningEvaluator()
        self.fit_params = fit_params or {}
        self.patience = patience

    def train(
        self, run_name, X_train, y_train, X_val, y_val,
        input_example=None, X_sample=None, y_sample=None,
        registered_model_name=None
    ):
        try:
            self.tracker.start_run(run_name=run_name)

            # === EarlyStopping se não estiver nos callbacks ===
            from tensorflow.keras.callbacks import EarlyStopping
            if "callbacks" not in self.fit_params and self.patience is not None:
                self.fit_params["callbacks"] = [EarlyStopping(monitor="val_loss", patience=self.patience, restore_best_weights=True)]

            # === Treinamento ===
            history = self.model.fit(
                X_train, y_train,
                validation_data=(X_val, y_val),
                **self.fit_params
            )
            preds = self.model.predict(X_val)

            # === Avaliação ===
            metrics = self.evaluator.evaluate(y_val, preds)

            if hasattr(self.model, "get_params"):
                wrapper = ModelWrapper(self.model)
                self.tracker.log_params(wrapper.get_params())

            self.tracker.log_metrics(metrics)

            self.tracker.log_model(
                self.model,
                artifact_path="model",
                input_example=input_example,
                X_sample=X_sample,
                y_sample=y_sample,
                registered_model_name=registered_model_name
            )

            # === Gráficos de treino ===
            plot_dir = "training_plots"
            os.makedirs(plot_dir, exist_ok=True)

            # Accuracy
            plt.figure()
            plt.plot(history.history.get("accuracy", []), label="Treino")
            plt.plot(history.history.get("val_accuracy", []), label="Validação")
            plt.title("Acurácia por Época")
            plt.xlabel("Época")
            plt.ylabel("Acurácia")
            plt.legend()
            acc_path = os.path.join(plot_dir, "accuracy.png")
            plt.savefig(acc_path)
            plt.close()

            # Loss
            plt.figure()
            plt.plot(history.history.get("loss", []), label="Treino")
            plt.plot(history.history.get("val_loss", []), label="Validação")
            plt.title("Loss por Época")
            plt.xlabel("Época")
            plt.ylabel("Loss")
            plt.legend()
            loss_path = os.path.join(plot_dir, "loss.png")
            plt.savefig(loss_path)
            plt.close()

            # Confusion Matrix & Precision-Recall Curve
            cm_path = plot_confusion_matrix(y_val, preds, output_dir=plot_dir)
            pr_path = plot_precision_recall_curves(y_val, preds, output_dir=plot_dir)

            mlflow.log_artifact(acc_path)
            mlflow.log_artifact(loss_path)
            mlflow.log_artifact(cm_path)
            mlflow.log_artifact(pr_path)

            self.tracker.end_run()
            return self.model

        except Exception as e:
            self.tracker.end_run()
            raise PipelineExecutionError(f"[DeepLearningTrainer] Erro durante treino: {e}") from e

import os
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split

from infra.mlflow.tracker import MlflowTracker
from service.ml.trainers.regression import RegressionTrainer

def main():
    # Configurar MLflow local
    os.environ["MLFLOW_TRACKING_URI"] = "file:./mlruns"

    # Carregar dataset
    data = load_diabetes()
    X, y = data.data, data.target

    # Split
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

    # Criar tracker
    tracker = MlflowTracker(experiment_name="regression_experiment")

    # Criar trainer
    trainer = RegressionTrainer(tracker=tracker)

    # Treinar modelo com input_example e assinatura
    model = trainer.train(
        'run_test_name',
        X_train,
        y_train,
        X_val,
        y_val,
        input_example=X_val[:5],
        X_sample=X_val,
        y_sample=y_val
    )

    print("✅ Modelo de regressão treinado e registrado no MLflow!")

if __name__ == "__main__":
    main()

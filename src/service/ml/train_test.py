import os
import mlflow.sklearn
import numpy as np

def load_model(run_id: str, artifact_path: str = "model"):
    """
    Carrega o modelo salvo no MLflow usando o run_id e artifact_path.

    Args:
        run_id (str): ID da run no MLflow.
        artifact_path (str): Caminho do artefato salvo (padrão "model").

    Returns:
        Modelo carregado pronto para predict.
    """
    model_uri = f"runs:/{run_id}/{artifact_path}"
    print(f"🔵 Carregando modelo de: {model_uri}")

    model = mlflow.sklearn.load_model(model_uri)
    return model

def predict(model, X_input):
    """
    Faz predição usando o modelo carregado.

    Args:
        model: Modelo carregado via MLflow.
        X_input (np.ndarray): Amostra de entrada para predição.

    Returns:
        Predição gerada pelo modelo.
    """
    return model.predict(X_input)

def main():
    # Configurar MLflow local
    os.environ["MLFLOW_TRACKING_URI"] = "file:./mlruns"

    # Defina o run_id da run salva
    RUN_ID = "f41ce2be276b44cb8ebd7fed785adc22"  # <- Insira o Run ID correto aqui

    # Carregar o modelo
    model = load_model(run_id=RUN_ID)

    # Criar exemplo de input (ajuste conforme seu modelo)
    # Exemplo para Iris dataset
    X_input = np.array([[5.1, 3.5, 1.4, 0.2]])

    # Fazer a predição
    prediction = predict(model, X_input)

    print(f"🔵 Predição para a amostra {X_input.tolist()}: {prediction.tolist()}")

if __name__ == "__main__":
    main()

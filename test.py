import os
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

from mltoolslib.core.ml.model_wrapper import ModelWrapper
from mltoolslib.core.ml.trainer_factory import TrainerFactory
from mltoolslib.infra.mlflow.tracker import MlflowTracker


def build_dl_model(input_shape, output_classes):
    model = Sequential()
    model.add(Dense(16, activation='relu', input_shape=(input_shape,)))
    model.add(Dense(8, activation='relu'))
    model.add(Dense(output_classes, activation='softmax'))
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def test_dl_model(model, X_train, y_train, X_val, y_val, name: str):
    print(f"🔧 Testando modelo DL: {name}")

    wrapper = ModelWrapper(model)
    print(f"🔍 Tipo inferido: {wrapper.get_model_type()}")

    # Caminho absoluto para experimento dentro do Databricks
    experiment_path = "/Users/alexandre.bastos@programmers.com.br/deep_learning_teste_model"
    tracker = MlflowTracker(experiment_path=experiment_path)

    # Cria trainer baseado no tipo do modelo
    trainer = TrainerFactory.create(model=model, tracker=tracker)

    trainer.train(
        run_name=f"{name}_dl_run",
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        input_example=X_val[:2],
        X_sample=X_val,
        y_sample=y_val,
        registered_model_name="modelo_teste_dl"  # Nome do modelo que será salvo em https://.../ml/models/meu_modelo_dl
    )

    print(f"✅ Treinamento de {name} finalizado!\n")


def main():
    data = load_iris()
    X_train, X_val, y_train, y_val = train_test_split(
        data.data, data.target, test_size=0.2, random_state=42
    )
    model_name = "KerasSequential"
    model = build_dl_model(input_shape=X_train.shape[1], output_classes=3)

    test_dl_model(model, X_train, y_train, X_val, y_val, name=model_name)


if __name__ == "__main__":
    main()

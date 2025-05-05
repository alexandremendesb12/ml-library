import os
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.cluster import KMeans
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

def test_model(model, X_train, y_train, X_val, y_val, name: str):
    print(f"🔧 Testando modelo: {name}")

    wrapper = ModelWrapper(model)
    print(f"🔍 Tipo inferido: {wrapper.get_model_type()}")

    tracker = MlflowTracker(experiment_name="factory_test_exp")
    trainer = TrainerFactory.create(model=model, tracker=tracker)

    if "clustering" in wrapper.get_model_type():
        trainer.train(
            run_name=f"{name}_run",
            X=X_train,
            input_example=X_val[:2],
            X_sample=X_val
        )
    else:
        trainer.train(
            run_name=f"{name}_run",
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            input_example=X_val[:2],
            X_sample=X_val,
            y_sample=y_val
        )
    print(f"✅ Treinamento de {name} finalizado!\n")

def main():
    os.environ["MLFLOW_TRACKING_URI"] = "file:./mlruns"

    # Dados base (usamos para todos)
    data = load_iris()
    X_train, X_val, y_train, y_val = train_test_split(data.data, data.target, test_size=0.2, random_state=42)

    # Modelos para teste
    modelos = [
        ("RandomForestClassifier", RandomForestClassifier()),
        ("RandomForestRegressor", RandomForestRegressor()),
        ("KMeans", KMeans(n_clusters=3)),
        ("KerasSequential", build_dl_model(input_shape=X_train.shape[1], output_classes=3))
    ]

    for nome, modelo in modelos:
        test_model(modelo, X_train, y_train, X_val, y_val, name=nome)

if __name__ == "__main__":
    main()

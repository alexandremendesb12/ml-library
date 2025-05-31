import os
import numpy as np
import matplotlib.pyplot as plt
import mlflow
from sklearn.metrics import (
    confusion_matrix, ConfusionMatrixDisplay,
    precision_recall_curve
)

def plot_confusion_matrix(y_true, y_pred, output_dir="training_plots"):
    """Plota e salva a matriz de confusão."""
    if y_pred.ndim > 1:
        y_pred = np.argmax(y_pred, axis=1)

    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(cmap=plt.cm.Blues)

    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, "confusion_matrix.png")
    plt.title("Matriz de Confusão")
    plt.savefig(path)
    plt.close()

    return path

def plot_precision_recall_curves(y_true, y_probs, output_dir="training_plots"):
    """Plota curvas precision-recall por classe."""
    if y_probs.ndim <= 1:
        return  # Só aplicável a problemas multiclasse com probabilidades

    n_classes = y_probs.shape[1]
    plt.figure(figsize=(8, 6))

    for class_idx in range(n_classes):
        precision, recall, _ = precision_recall_curve(
            (np.array(y_true) == class_idx).astype(int),
            y_probs[:, class_idx]
        )
        plt.plot(recall, precision, label=f"Classe {class_idx}")

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision vs Recall por Classe")
    plt.legend()

    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, "precision_recall_curve.png")
    plt.savefig(path)
    plt.close()

    return path

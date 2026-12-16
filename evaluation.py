"""Module d'évaluation et de visualisation des performances du modèle."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def evaluate_model(y_test: pd.Series, y_pred: np.ndarray, y_prob: np.ndarray) -> dict:
    """Calcule les métriques de classification et le rapport détaillé."""
    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred)),
        "recall": float(recall_score(y_test, y_pred, pos_label=1)),
        "f1_score": float(f1_score(y_test, y_pred)),
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "classification_report": classification_report(
            y_test, y_pred, target_names=["Non résilié (0)", "Résilié (1)"]
        ),
    }


def plot_evaluation_results(
    metrics: dict, y_test: pd.Series, y_pred: np.ndarray, y_prob: np.ndarray
) -> None:
    """Affiche la matrice de confusion, la courbe ROC, les métriques et Réel vs Prédit."""
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))

    # 1. Matrice de confusion
    sns.heatmap(
        metrics["confusion_matrix"],
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Non (0)", "Oui (1)"],
        yticklabels=["Non (0)", "Oui (1)"],
        ax=axes[0, 0],
    )
    axes[0, 0].set_title("Matrice de confusion")
    axes[0, 0].set_xlabel("Prédiction")
    axes[0, 0].set_ylabel("Réalité")

    # 2. Courbe ROC + Score AUC
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    axes[0, 1].plot(fpr, tpr, linewidth=2.5, label=f"AUC = {metrics['roc_auc']:.4f}")
    axes[0, 1].plot([0, 1], [0, 1], linestyle="--", color="gray")
    axes[0, 1].set_title("Courbe ROC")
    axes[0, 1].set_xlabel("Taux de faux positifs (FPR)")
    axes[0, 1].set_ylabel("Taux de vrais positifs (Recall)")
    axes[0, 1].legend()

    # 3. Comparaison des prédictions et des valeurs réelles
    comp_df = pd.DataFrame({"Réalité": y_test.values, "Prédiction": y_pred})
    comp_counts = comp_df.groupby(["Réalité", "Prédiction"]).size().reset_index(name="Effectif")
    sns.barplot(data=comp_counts, x="Réalité", y="Effectif", hue="Prédiction", ax=axes[1, 0])
    axes[1, 0].set_title("Comparaison des valeurs réelles et prédites")

    # 4. Visualisation des performances
    perf_names = ["Accuracy", "Precision", "Recall (résilié)", "F1-score", "ROC-AUC"]
    perf_vals = [
        metrics["accuracy"],
        metrics["precision"],
        metrics["recall"],
        metrics["f1_score"],
        metrics["roc_auc"],
    ]
    axes[1, 1].barh(perf_names, perf_vals, color="#2b6cb0")
    axes[1, 1].set_xlim(0, 1.05)
    axes[1, 1].set_title("Synthèse des performances")
    for idx, val in enumerate(perf_vals):
        axes[1, 1].text(val + 0.015, idx, f"{val:.3f}", va="center")

    plt.tight_layout()
    plt.show()

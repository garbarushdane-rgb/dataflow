"""Module d'entraînement, d'évaluation et de sauvegarde du modèle (Régression Logistique)."""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.cleaning import clean_data, load_raw_data
from src.preprocessing import build_preprocessor, prepare_features_and_target

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "churn_logistic_regression.joblib"
RANDOM_STATE = 42


def train_and_evaluate_model(
    data_path: Path | str | None = None,
    model_path: Path | str = DEFAULT_MODEL_PATH,
    progress_callback=None,
) -> dict:
    """
    Exécute le pipeline complet : chargement, nettoyage, séparation train/test,
    entraînement de la régression logistique, évaluation et sauvegarde joblib.
    """
    if progress_callback:
        progress_callback(0.15, "Chargement et nettoyage des données...")

    df_raw = load_raw_data(data_path) if data_path else load_raw_data()
    df_clean, cleaning_report = clean_data(df_raw)
    X, y, missing_target_count = prepare_features_and_target(df_clean)

    if progress_callback:
        progress_callback(0.35, "Séparation train/test stratifiée...")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    if progress_callback:
        progress_callback(0.60, "Entraînement de la régression logistique...")

    pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    pipeline.fit(X_train, y_train)

    if progress_callback:
        progress_callback(0.80, "Calcul des métriques et des coefficients...")

    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_prob)

    # Extraction des noms de variables après OneHotEncoder et des coefficients associés
    feature_names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    clean_names = [name.replace("num__", "").replace("cat__", "") for name in feature_names]
    coefs = pipeline.named_steps["classifier"].coef_[0]

    coef_df = pd.DataFrame(
        {
            "Variable": clean_names,
            "Coefficient": coefs,
            "Impact_absolu": np.abs(coefs),
        }
    ).sort_values("Impact_absolu", ascending=False)

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred)),
        "recall_resilie": float(recall_score(y_test, y_pred, pos_label=1)),
        "f1_score": float(f1_score(y_test, y_pred)),
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "roc_curve": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
        "y_test": y_test.tolist(),
        "y_pred": y_pred.tolist(),
        "y_prob": y_prob.tolist(),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "missing_target_excluded": missing_target_count,
        "cleaning_report": cleaning_report,
    }

    bundle = {
        "pipeline": pipeline,
        "metrics": metrics,
        "coefficients": coef_df,
        "random_state": RANDOM_STATE,
    }

    if progress_callback:
        progress_callback(0.95, "Sauvegarde du modèle avec joblib...")

    save_path = Path(model_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, save_path)

    if progress_callback:
        progress_callback(1.0, "Entraînement terminé avec succès !")

    return bundle


def load_trained_model(model_path: Path | str = DEFAULT_MODEL_PATH) -> dict | None:
    """Recharge le modèle entraîné depuis le disque s'il existe."""
    path = Path(model_path)
    if not path.exists():
        return None
    return joblib.load(path)

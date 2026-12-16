"""Module de construction, entraînement et prédiction par Régression Logistique."""

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.preprocessing import CATEGORICAL_FEATURES, NUMERIC_FEATURES, build_preprocessor


def train_logistic_regression(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    max_iter: int = 1000,
    random_state: int = 42,
) -> Pipeline:
    """Crée et entraîne un Pipeline Scikit-learn avec LogisticRegression."""
    pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "classifier",
                LogisticRegression(
                    max_iter=max_iter,
                    class_weight="balanced",
                    random_state=random_state,
                ),
            ),
        ]
    )
    pipeline.fit(X_train, y_train)
    return pipeline


def predict_with_probabilities(model: Pipeline, X: pd.DataFrame) -> tuple:
    """Retourne les classes prédites (0/1) et les probabilités de résiliation."""
    y_pred = model.predict(X)
    y_prob = model.predict_proba(X)[:, 1]
    return y_pred, y_prob


def predict_single_subscriber(model: Pipeline, subscriber_data: dict) -> dict:
    """Prédit la classe et la probabilité de résiliation pour un abonné donné."""
    ordered_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    df_input = pd.DataFrame([subscriber_data])[ordered_cols]
    pred_class = int(model.predict(df_input)[0])
    prob = float(model.predict_proba(df_input)[0, 1])
    return {
        "classe_predite": pred_class,
        "libelle": "Risque de résiliation" if pred_class == 1 else "Faible risque",
        "probabilite_pct": round(prob * 100.0, 2),
    }

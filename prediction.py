"""Module de prédiction pour un nouvel abonné à partir du pipeline sauvegardé."""

import pandas as pd
from src.preprocessing import CATEGORICAL_FEATURES, NUMERIC_FEATURES


def predict_subscriber_churn(model_bundle: dict, subscriber_data: dict) -> dict:
    """
    Prédit le risque de résiliation d'un abonné en utilisant exactement
    le même pipeline de prétraitement que lors de l'entraînement.
    """
    if model_bundle is None or "pipeline" not in model_bundle:
        raise ValueError("Le modèle n'est pas encore entraîné ou chargé.")

    pipeline = model_bundle["pipeline"]
    ordered_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    input_df = pd.DataFrame([subscriber_data])[ordered_cols]

    pred_class = int(pipeline.predict(input_df)[0])
    prob_resilie = float(pipeline.predict_proba(input_df)[0, 1])
    prob_pct = round(prob_resilie * 100.0, 2)

    if prob_resilie >= 0.60:
        niveau_risque = "Élevé"
    elif prob_resilie >= 0.35:
        niveau_risque = "Moyen"
    else:
        niveau_risque = "Faible"

    label_texte = "Risque de résiliation" if pred_class == 1 else "Faible risque"

    return {
        "classe_predite": pred_class,
        "label_texte": label_texte,
        "probabilite_pct": prob_pct,
        "niveau_risque": niveau_risque,
    }

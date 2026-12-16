"""Module de nettoyage et de prétraitement Scikit-learn (sans fuite de données)."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

EXCLUDED_COLUMNS = ["id_client", "date_activation", "resilie", "motif_resiliation"]

NUMERIC_FEATURES = [
    "age",
    "appels_min",
    "data_mo",
    "sms",
    "depense_fcfa",
    "nb_recharges",
    "reclamations_3m",
    "note_reseau",
    "variation_conso_pct",
]

CATEGORICAL_FEATURES = [
    "departement",
    "zone",
    "type_offre",
    "mobile_money",
]


def _normalize_oui_non(series: pd.Series) -> pd.Series:
    """Uniformise les valeurs oui/non, 1/0, O/N en 'oui' ou 'non'."""
    mapping = {"oui": "oui", "o": "oui", "1": "oui", "non": "non", "n": "non", "0": "non"}
    return series.astype("string").str.strip().str.lower().map(mapping)


def clean_dataset(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Nettoie le dataset brut : doublons, casse/espaces, montants, valeurs aberrantes."""
    df = df_raw.copy()
    df = df.drop_duplicates().reset_index(drop=True)

    df["departement"] = df["departement"].astype("string").str.strip().str.title()
    df["zone"] = df["zone"].astype("string").str.strip().str.lower()

    offre = (
        df["type_offre"]
        .astype("string")
        .str.strip()
        .str.lower()
        .str.replace("-", "", regex=False)
        .str.replace("é", "e", regex=False)
    )
    df["type_offre"] = offre.map({"prepaye": "prépayé", "postpaye": "postpayé"})

    df["depense_fcfa"] = pd.to_numeric(
        df["depense_fcfa"]
        .astype(str)
        .str.replace("FCFA", "", regex=False)
        .str.replace(" ", "", regex=False),
        errors="coerce",
    )

    df.loc[(df["age"] <= 0) | (df["age"] > 100), "age"] = np.nan
    df.loc[df["data_mo"] < 0, "data_mo"] = np.nan
    ko_mask = df["data_mo"] > 200_000
    df.loc[ko_mask, "data_mo"] = df.loc[ko_mask, "data_mo"] / 1024.0

    df["mobile_money"] = _normalize_oui_non(df["mobile_money"])
    df["resilie"] = _normalize_oui_non(df["resilie"])
    return df


def split_features_target(
    df_clean: pd.DataFrame, test_size: float = 0.20, random_state: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Sépare X et y (en excluant les cibles manquantes) puis divise train/test de façon stratifiée."""
    df_valid = df_clean[df_clean["resilie"].notna()].copy()
    y = (df_valid["resilie"] == "oui").astype(int)
    X = df_valid.drop(columns=EXCLUDED_COLUMNS).replace({pd.NA: None})

    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=random_state)


def build_preprocessor() -> ColumnTransformer:
    """Construit le ColumnTransformer (SimpleImputer, StandardScaler, OneHotEncoder)."""
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, NUMERIC_FEATURES),
            ("cat", cat_pipe, CATEGORICAL_FEATURES),
        ]
    )

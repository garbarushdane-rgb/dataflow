"""Module de chargement et de nettoyage des données brutes des abonnés."""

from pathlib import Path
import numpy as np
import pandas as pd

DEFAULT_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "abonnes_brut_graine7.csv"


def load_raw_data(data_path: Path | str = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Charge le fichier CSV brut en vérifiant son existence."""
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Le fichier de données est introuvable : {path}. "
            "Vérifiez qu'il se trouve bien dans le dossier data/."
        )
    return pd.read_csv(path)


def _normalize_oui_non(series: pd.Series) -> pd.Series:
    """Uniformise les valeurs booléennes textuelles (oui/non, 1/0, O/N) en 'oui' / 'non'."""
    mapping = {
        "oui": "oui",
        "o": "oui",
        "1": "oui",
        "non": "non",
        "n": "non",
        "0": "non",
    }
    return series.astype("string").str.strip().str.lower().map(mapping)


def _normalize_type_offre(series: pd.Series) -> pd.Series:
    """Harmonise la colonne type_offre en 'prépayé' ou 'postpayé'."""
    cleaned = (
        series.astype("string")
        .str.strip()
        .str.lower()
        .str.replace("-", "", regex=False)
        .str.replace("é", "e", regex=False)
    )
    return cleaned.map({"prepaye": "prépayé", "postpaye": "postpayé"})


def clean_data(df_raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Nettoie le DataFrame brut et retourne (df_propre, rapport_nettoyage)."""
    df = df_raw.copy()
    n_initial = len(df)

    # 1. Suppression des doublons exacts
    n_duplicates = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)

    # 2. Nettoyage des espaces et harmonisation des catégories
    df["departement"] = df["departement"].astype("string").str.strip().str.title()
    df["zone"] = df["zone"].astype("string").str.strip().str.lower()
    df["type_offre"] = _normalize_type_offre(df["type_offre"])

    # 3. Conversion de depense_fcfa (suppression de 'FCFA' et des espaces)
    df["depense_fcfa"] = pd.to_numeric(
        df["depense_fcfa"]
        .astype(str)
        .str.replace("FCFA", "", regex=False)
        .str.replace(" ", "", regex=False),
        errors="coerce",
    )

    # 4. Valeurs aberrantes numériques -> NaN (traitées ensuite par SimpleImputer)
    df.loc[(df["age"] <= 0) | (df["age"] > 100), "age"] = np.nan
    df.loc[df["data_mo"] < 0, "data_mo"] = np.nan
    ko_mask = df["data_mo"] > 200_000
    df.loc[ko_mask, "data_mo"] = df.loc[ko_mask, "data_mo"] / 1024.0

    # 5. Uniformisation des colonnes oui/non et 1/0
    df["mobile_money"] = _normalize_oui_non(df["mobile_money"])
    df["resilie"] = _normalize_oui_non(df["resilie"])

    report = {
        "lignes_initiales": n_initial,
        "doublons_supprimes": n_duplicates,
        "lignes_apres_nettoyage": len(df),
    }
    return df, report

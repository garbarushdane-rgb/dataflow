"""Module d'exploration et de visualisation exploratoire des données CSV."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

DEFAULT_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "abonnes_brut_graine7.csv"


def load_dataset(data_path: Path | str = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Charge le fichier CSV réel et vérifie sa présence."""
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(f"Fichier CSV introuvable : {path}")
    return pd.read_csv(path)


def summarize_dataset(df: pd.DataFrame) -> dict:
    """Calcule les indicateurs de base du dataset (dimensions, types, manquants, doublons)."""
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()
    return {
        "n_rows": int(df.shape[0]),
        "n_cols": int(df.shape[1]),
        "n_duplicates": int(df.duplicated().sum()),
        "n_missing_total": int(df.isna().sum().sum()),
        "missing_by_col": df.isna().sum(),
        "dtypes": df.dtypes,
        "num_cols": num_cols,
        "cat_cols": cat_cols,
    }


def plot_exploratory_analysis(df_clean: pd.DataFrame) -> None:
    """Génère les graphiques d'analyse exploratoire (Matplotlib + Seaborn) sur données réelles."""
    sns.set_theme(style="whitegrid")
    df_valid = df_clean[df_clean["resilie"].notna()].copy()

    # 1. Histogrammes des variables numériques clés
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, col in zip(axes.ravel(), ["variation_conso_pct", "depense_fcfa", "age", "appels_min"]):
        sns.histplot(data=df_valid, x=col, hue="resilie", bins=30, ax=ax)
        ax.set_title(f"Distribution de {col} selon la résiliation")
    plt.tight_layout()
    plt.show()

    # 2. Diagrammes en barres des variables catégorielles
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    sns.countplot(data=df_valid, x="type_offre", hue="resilie", ax=axes[0])
    axes[0].set_title("Résiliation par type d'offre")

    sns.countplot(data=df_valid, x="zone", hue="resilie", ax=axes[1])
    axes[1].set_title("Résiliation par zone")

    sns.countplot(data=df_valid, x="mobile_money", hue="resilie", ax=axes[2])
    axes[2].set_title("Résiliation selon Mobile Money")
    plt.tight_layout()
    plt.show()

    # 3. Nuage de points pertinent (appels_min vs depense_fcfa)
    plt.figure(figsize=(8, 5))
    sns.scatterplot(data=df_valid, x="appels_min", y="depense_fcfa", hue="resilie", alpha=0.55)
    plt.title("Nuage de points : appels_min vs depense_fcfa")
    plt.tight_layout()
    plt.show()

    # 4. Matrice de corrélation (Heatmap)
    num_df = df_valid.select_dtypes(include=[np.number]).copy()
    num_df["resilie_num"] = (df_valid["resilie"] == "oui").astype(int)
    plt.figure(figsize=(10, 7))
    sns.heatmap(num_df.corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
    plt.title("Matrice de corrélation (variables numériques et cible)")
    plt.tight_layout()
    plt.show()

    # 5. Visualisation des valeurs manquantes
    na_counts = df_clean.isna().sum()
    na_counts = na_counts[na_counts > 0].sort_values()
    if not na_counts.empty:
        plt.figure(figsize=(8, 4))
        na_counts.plot(kind="barh", color="#d9534f")
        plt.title("Valeurs manquantes par colonne (après nettoyage des anomalies)")
        plt.xlabel("Nombre de valeurs manquantes")
        plt.tight_layout()
        plt.show()

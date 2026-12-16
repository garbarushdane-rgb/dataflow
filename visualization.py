"""Module de visualisation (Plotly, Matplotlib, Seaborn) à partir des données réelles."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns

BG_MAIN = "#0b132b"
BG_CARD = "#1c2541"
ACCENT = "#00d4ff"
ACCENT_ALT = "#2dd4bf"
DANGER = "#ff4d6d"
TEXT_WHITE = "#f8fafc"


def _apply_plotly_theme(fig: go.Figure) -> go.Figure:
    """Applique le thème bleu nuit / turquoise aux graphiques Plotly."""
    fig.update_layout(
        paper_bgcolor=BG_CARD,
        plot_bgcolor=BG_MAIN,
        font=dict(color=TEXT_WHITE),
        margin=dict(l=40, r=20, t=50, b=40),
    )
    fig.update_xaxes(gridcolor="#2b3a67", zerolinecolor="#2b3a67")
    fig.update_yaxes(gridcolor="#2b3a67", zerolinecolor="#2b3a67")
    return fig


def _apply_mpl_theme(fig: plt.Figure, ax: plt.Axes) -> plt.Figure:
    """Applique le thème bleu nuit aux graphiques Matplotlib / Seaborn."""
    fig.patch.set_facecolor(BG_CARD)
    ax.set_facecolor(BG_MAIN)
    ax.tick_params(colors=TEXT_WHITE)
    ax.xaxis.label.set_color(TEXT_WHITE)
    ax.yaxis.label.set_color(TEXT_WHITE)
    ax.title.set_color(TEXT_WHITE)
    for spine in ax.spines.values():
        spine.set_color("#334155")
    return fig


def plot_numeric_histogram(df: pd.DataFrame, column: str) -> go.Figure:
    """Histogramme interactif Plotly d'une variable numérique selon la résiliation."""
    plot_df = df.dropna(subset=[column]).copy()
    plot_df["Statut"] = plot_df["resilie"].fillna("Inconnu")
    fig = px.histogram(
        plot_df,
        x=column,
        color="Statut",
        barmode="overlay",
        nbins=30,
        title=f"Distribution de {column}",
        color_discrete_map={"non": ACCENT, "oui": DANGER, "Inconnu": "#94a3b8"},
        opacity=0.72,
    )
    return _apply_plotly_theme(fig)


def plot_categorical_bar(df: pd.DataFrame, column: str) -> go.Figure:
    """Diagramme en barres interactif Plotly d'une variable catégorielle."""
    counts = (
        df[column]
        .fillna("Non renseigné")
        .value_counts()
        .reset_index()
    )
    counts.columns = [column, "Nombre d'abonnés"]
    fig = px.bar(
        counts,
        x=column,
        y="Nombre d'abonnés",
        title=f"Répartition par {column}",
        color_discrete_sequence=[ACCENT],
    )
    return _apply_plotly_theme(fig)


def plot_correlation_heatmap(df: pd.DataFrame) -> plt.Figure:
    """Matrice de corrélation (Heatmap Seaborn) des variables numériques."""
    num_df = df.select_dtypes(include=[np.number]).copy()
    if "resilie" in df.columns:
        num_df["resilie_num"] = df["resilie"].map({"oui": 1, "non": 0})
    corr = num_df.corr()

    fig, ax = plt.subplots(figsize=(9, 6.5))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_title("Matrice de corrélation des variables numériques")
    plt.xticks(rotation=35, ha="right")
    plt.yticks(rotation=0)
    _apply_mpl_theme(fig, ax)
    plt.tight_layout()
    return fig


def plot_outliers_boxplot(df: pd.DataFrame, column: str) -> go.Figure:
    """Boxplot interactif Plotly pour visualiser les valeurs aberrantes."""
    plot_df = df.dropna(subset=[column]).copy()
    fig = px.box(
        plot_df,
        y=column,
        points="outliers",
        title=f"Détection des valeurs aberrantes : {column}",
        color_discrete_sequence=[ACCENT_ALT],
    )
    return _apply_plotly_theme(fig)


def compute_iqr_outliers(df: pd.DataFrame, numeric_cols: list[str]) -> pd.DataFrame:
    """Calcule le nombre de valeurs aberrantes par colonne selon la méthode IQR."""
    rows = []
    for col in numeric_cols:
        series = df[col].dropna()
        if series.empty:
            continue
        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1
        low = q1 - 1.5 * iqr
        high = q3 + 1.5 * iqr
        n_out = int(((series < low) | (series > high)).sum())
        rows.append(
            {
                "Variable": col,
                "Borne inf (IQR)": round(float(low), 2),
                "Borne sup (IQR)": round(float(high), 2),
                "Valeurs aberrantes": n_out,
                "Pourcentage (%)": round((n_out / len(series)) * 100, 2),
            }
        )
    return pd.DataFrame(rows)


def plot_missing_values(df: pd.DataFrame) -> go.Figure:
    """Graphique interactif des valeurs manquantes par colonne."""
    na_counts = df.isna().sum()
    na_df = pd.DataFrame(
        {"Colonne": na_counts.index, "Valeurs manquantes": na_counts.values}
    ).sort_values("Valeurs manquantes", ascending=True)
    fig = px.bar(
        na_df,
        x="Valeurs manquantes",
        y="Colonne",
        orientation="h",
        title="Analyse des valeurs manquantes par colonne",
        color_discrete_sequence=[DANGER],
    )
    return _apply_plotly_theme(fig)


def plot_confusion_matrix_plotly(cm: list[list[int]]) -> go.Figure:
    """Matrice de confusion interactive Plotly."""
    z = np.array(cm)
    labels = ["Non résilié (0)", "Résilié (1)"]
    fig = px.imshow(
        z,
        x=labels,
        y=labels,
        text_auto=True,
        color_continuous_scale="Blues",
        title="Matrice de confusion (jeu de test)",
    )
    fig.update_xaxes(title="Prédiction")
    fig.update_yaxes(title="Réalité")
    return _apply_plotly_theme(fig)


def plot_roc_curve_plotly(fpr: list[float], tpr: list[float], roc_auc: float) -> go.Figure:
    """Courbe ROC interactive Plotly avec score AUC."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=fpr,
            y=tpr,
            mode="lines",
            name=f"Régression Logistique (AUC = {roc_auc:.4f})",
            line=dict(color=ACCENT, width=3),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Aléatoire (0.50)",
            line=dict(color="#94a3b8", dash="dash"),
        )
    )
    fig.update_layout(
        title=f"Courbe ROC (AUC = {roc_auc:.4f})",
        xaxis_title="Taux de faux positifs (FPR)",
        yaxis_title="Taux de vrais positifs (Recall)",
    )
    return _apply_plotly_theme(fig)


def plot_pred_vs_actual(y_test: list[int], y_pred: list[int], y_prob: list[float]) -> go.Figure:
    """Compare les valeurs réelles et les prédictions du modèle sur le jeu de test."""
    comp_df = pd.DataFrame(
        {
            "Réalité": ["Résilié (1)" if v == 1 else "Non résilié (0)" for v in y_test],
            "Prédiction": ["Résilié (1)" if v == 1 else "Non résilié (0)" for v in y_pred],
            "Probabilité": y_prob,
        }
    )
    grouped = (
        comp_df.groupby(["Réalité", "Prédiction"])
        .size()
        .reset_index(name="Nombre de clients")
    )
    fig = px.bar(
        grouped,
        x="Réalité",
        y="Nombre de clients",
        color="Prédiction",
        barmode="group",
        text_auto=True,
        title="Comparaison des prédictions et des valeurs réelles",
        color_discrete_map={"Non résilié (0)": ACCENT_ALT, "Résilié (1)": DANGER},
    )
    return _apply_plotly_theme(fig)

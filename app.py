"""Application Web Streamlit de Data Science et Régression Logistique."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from src.web_pipeline import (
    detect_iqr_outliers,
    smart_clean_dataframe,
    train_logistic_pipeline,
)

DEFAULT_CSV_PATH = Path(__file__).resolve().parent / "data" / "abonnes_brut_graine7.csv"

st.set_page_config(
    page_title="DataFlow ML — Régression Logistique",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Design SaaS sobre : sidebar sombre (#0f172a), fond très clair (#f8fafc), cartes blanches
st.markdown(
    """
    <style>
        .stApp {
            background-color: #f8fafc;
            color: #0f172a;
        }
        section[data-testid="stSidebar"] {
            background-color: #0f172a;
            color: #f8fafc;
        }
        section[data-testid="stSidebar"] * {
            color: #f8fafc !important;
        }
        section[data-testid="stSidebar"] input,
        section[data-testid="stSidebar"] select {
            color: #0f172a !important;
        }
        .saas-card {
            background-color: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 10px;
            padding: 18px 20px;
            margin-bottom: 12px;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        }
        .saas-card-accent {
            border-left: 4px solid #2563eb;
        }
        .kpi-label {
            font-size: 0.8rem;
            font-weight: 600;
            color: #64748b;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }
        .kpi-value {
            font-size: 1.75rem;
            font-weight: 700;
            color: #0f172a;
            margin: 4px 0;
        }
        .kpi-sub {
            font-size: 0.82rem;
            color: #64748b;
        }
        .stButton > button {
            background-color: #2563eb;
            color: #ffffff !important;
            border-radius: 8px;
            border: none;
            font-weight: 600;
            padding: 0.5rem 1.2rem;
        }
        .stButton > button:hover {
            background-color: #1d4ed8;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

sns.set_theme(style="whitegrid")


def render_kpi(title: str, value: str, subtitle: str = "", accent: bool = False) -> None:
    """Affiche une carte statistique SaaS lisible."""
    cls = "saas-card saas-card-accent" if accent else "saas-card"
    sub_html = f'<div class="kpi-sub">{subtitle}</div>' if subtitle else ""
    st.markdown(
        f"""
        <div class="{cls}">
            <div class="kpi-label">{title}</div>
            <div class="kpi-value">{value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data
def load_csv_source(uploaded_bytes, file_name: str) -> pd.DataFrame:
    """Charge un CSV importé ou le dataset par défaut."""
    if uploaded_bytes is not None:
        return pd.read_csv(uploaded_bytes)
    if DEFAULT_CSV_PATH.exists():
        return pd.read_csv(DEFAULT_CSV_PATH)
    raise FileNotFoundError("Aucun fichier CSV importé et dataset par défaut introuvable.")


# Initialisation de la navigation
PAGES = [
    "1. Accueil",
    "2. Dashboard",
    "3. Exploration",
    "4. Prétraitement",
    "5. Modèle",
    "6. Évaluation",
    "7. Prédiction",
]
if "nav_page" not in st.session_state:
    st.session_state["nav_page"] = PAGES[0]

# Sidebar : importation CSV + sélection cible + navigation
st.sidebar.title("📊 DataFlow ML")
st.sidebar.caption("Analyse CSV & Régression Logistique")

uploaded_file = st.sidebar.file_uploader("Importer un fichier CSV", type=["csv"])
file_label = uploaded_file.name if uploaded_file is not None else "abonnes_brut_graine7.csv (défaut)"

try:
    df_raw = load_csv_source(uploaded_file, file_label)
except Exception as exc:
    st.error(f"Erreur lors du chargement du fichier CSV : {exc}")
    st.stop()

# Réinitialiser le modèle si le fichier change
if st.session_state.get("loaded_file") != file_label:
    st.session_state["loaded_file"] = file_label
    st.session_state["df_clean"] = None
    st.session_state["clean_actions"] = []
    st.session_state["model_result"] = None

# Sélection de la variable cible
all_cols = df_raw.columns.tolist()
default_target_idx = all_cols.index("resilie") if "resilie" in all_cols else len(all_cols) - 1
target_col = st.sidebar.selectbox("Variable cible (y)", all_cols, index=default_target_idx)

selected_page = st.sidebar.radio("Navigation", PAGES, key="nav_page")
st.sidebar.markdown("---")
st.sidebar.caption(f"Source : {file_label}")

# Nettoyage courant (ou utilisation du df nettoyé enregistré)
if st.session_state.get("df_clean") is None:
    df_clean_auto, actions_auto = smart_clean_dataframe(df_raw, drop_duplicates=True)
    st.session_state["df_clean"] = df_clean_auto
    st.session_state["clean_actions"] = actions_auto

df_clean: pd.DataFrame = st.session_state["df_clean"]
num_cols_clean = df_clean.select_dtypes(include=[np.number]).columns.tolist()
cat_cols_clean = [c for c in df_clean.columns if c not in num_cols_clean]


# ==============================================================================
# PAGE 1 : ACCUEIL
# ==============================================================================
if selected_page == "1. Accueil":
    st.title("DataFlow ML — Plateforme d'Analyse & Régression Logistique")
    st.markdown(
        """
        <div class="saas-card saas-card-accent">
            <h3>Présentation du projet</h3>
            <p>
                Cette application Web interactive permet d'importer n'importe quel fichier CSV,
                d'explorer sa structure, de nettoyer et préparer les variables, d'entraîner un modèle
                de <strong>Régression Logistique (Scikit-learn)</strong> et de réaliser des prédictions en temps réel.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        render_kpi("1. Explorer", "EDA complète", "Statistiques, graphiques et détection d'anomalies")
    with c2:
        render_kpi("2. Modéliser", "Régression Logistique", "Pipeline Scikit-learn sans fuite de données")
    with c3:
        render_kpi("3. Prédire", "Temps réel", "Formulaire dynamique et probabilité estimée")

    st.subheader("Fonctionnement en 6 étapes")
    st.markdown(
        """
        1. **Importer un CSV** depuis le menu latéral (ou utiliser le jeu de données chargé par défaut) et choisir la **variable cible**.
        2. Consulter le **Dashboard** pour les indicateurs globaux.
        3. Analyser les distributions, corrélations et valeurs aberrantes dans **Exploration**.
        4. Configurer les transformations et les variables explicatives dans **Prétraitement**.
        5. Entraîner la **Régression Logistique** dans **Modèle** et vérifier ses scores dans **Évaluation**.
        6. Tester de nouveaux cas dans **Prédiction**.
        """
    )

    def go_to_dashboard():
        st.session_state["nav_page"] = "2. Dashboard"

    st.button("Commencer l'analyse →", on_click=go_to_dashboard)


# ==============================================================================
# PAGE 2 : DASHBOARD
# ==============================================================================
elif selected_page == "2. Dashboard":
    st.title("Dashboard — Vue d'ensemble")
    st.caption(f"Données analysées : `{file_label}` | Cible sélectionnée : `{target_col}`")

    n_rows, n_cols = df_raw.shape
    num_raw = df_raw.select_dtypes(include=[np.number]).columns.tolist()
    cat_raw = [c for c in df_raw.columns if c not in num_raw]
    n_missing = int(df_raw.isna().sum().sum())
    n_dup = int(df_raw.duplicated().sum())

    c1, c2, c3 = st.columns(3)
    with c1:
        render_kpi("Observations", f"{n_rows:,}".replace(",", " "), "Nombre total de lignes (brut)", accent=True)
    with c2:
        render_kpi("Variables", str(n_cols), "Nombre total de colonnes")
    with c3:
        render_kpi("Variables numériques", str(len(num_raw)), ", ".join(num_raw[:4]) + ("..." if len(num_raw) > 4 else ""))

    c4, c5, c6 = st.columns(3)
    with c4:
        render_kpi("Variables catégorielles", str(len(cat_raw)), ", ".join(cat_raw[:4]) + ("..." if len(cat_raw) > 4 else ""))
    with c5:
        render_kpi("Valeurs manquantes", f"{n_missing:,}".replace(",", " "), "Cellules vides détectées")
    with c6:
        render_kpi("Doublons exacts", str(n_dup), "Lignes identiques dans le CSV")

    st.subheader(f"Distribution de la variable cible (`{target_col}`)")
    fig, ax = plt.subplots(figsize=(7, 3.8))
    target_counts = df_clean[target_col].fillna("Manquant").value_counts()
    sns.barplot(x=target_counts.index.astype(str), y=target_counts.values, color="#2563eb", ax=ax)
    ax.set_xlabel(target_col)
    ax.set_ylabel("Nombre d'observations")
    ax.set_title(f"Répartition des classes de `{target_col}` (après nettoyage)")
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


# ==============================================================================
# PAGE 3 : EXPLORATION
# ==============================================================================
elif selected_page == "3. Exploration":
    st.title("Exploration des données")

    st.subheader("Aperçu du fichier CSV (.head())")
    st.dataframe(df_clean.head(15), use_container_width=True)

    st.subheader("Statistiques descriptives")
    st.dataframe(df_clean.describe(include="all").round(2), use_container_width=True)

    st.markdown("---")
    col_h, col_b = st.columns(2)

    with col_h:
        st.subheader("Histogramme (variable numérique)")
        if num_cols_clean:
            sel_num = st.selectbox("Variable numérique", num_cols_clean)
            fig, ax = plt.subplots(figsize=(6, 4))
            sns.histplot(data=df_clean, x=sel_num, hue=target_col if df_clean[target_col].nunique() <= 6 else None, bins=30, ax=ax)
            ax.set_title(f"Distribution de {sel_num}")
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
        else:
            st.info("Aucune variable numérique disponible.")

    with col_b:
        st.subheader("Diagramme en barres (variable catégorielle)")
        if cat_cols_clean:
            sel_cat = st.selectbox("Variable catégorielle", cat_cols_clean)
            fig, ax = plt.subplots(figsize=(6, 4))
            top_cats = df_clean[sel_cat].fillna("Manquant").value_counts().head(12)
            sns.barplot(x=top_cats.values, y=top_cats.index.astype(str), color="#2563eb", ax=ax)
            ax.set_title(f"Top modalités de {sel_cat}")
            ax.set_xlabel("Effectif")
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
        else:
            st.info("Aucune variable catégorielle disponible.")

    st.markdown("---")
    col_sc, col_hm = st.columns(2)

    with col_sc:
        st.subheader("Nuage de points")
        if len(num_cols_clean) >= 2:
            x_var = st.selectbox("Axe X", num_cols_clean, index=0)
            y_var = st.selectbox("Axe Y", num_cols_clean, index=min(1, len(num_cols_clean) - 1))
            fig, ax = plt.subplots(figsize=(6, 4.2))
            sns.scatterplot(
                data=df_clean,
                x=x_var,
                y=y_var,
                hue=target_col if df_clean[target_col].nunique() <= 6 else None,
                alpha=0.55,
                ax=ax,
            )
            ax.set_title(f"{x_var} vs {y_var}")
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

    with col_hm:
        st.subheader("Matrice de corrélation (Heatmap)")
        if len(num_cols_clean) >= 2:
            fig, ax = plt.subplots(figsize=(6.5, 4.5))
            corr = df_clean[num_cols_clean].corr()
            sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
            ax.set_title("Corrélations numériques")
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

    st.markdown("---")
    st.subheader("Analyse des valeurs aberrantes (Méthode IQR)")
    if num_cols_clean:
        out_df = detect_iqr_outliers(df_clean, num_cols_clean)
        col_ot, col_op = st.columns(2)
        with col_ot:
            st.dataframe(out_df, use_container_width=True, hide_index=True)
        with col_op:
            sel_box = st.selectbox("Boxplot de la variable", num_cols_clean, key="box_var")
            fig, ax = plt.subplots(figsize=(6, 3.8))
            sns.boxplot(x=df_clean[sel_box].dropna(), color="#3b82f6", ax=ax)
            ax.set_title(f"Boxplot : {sel_box}")
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)


# ==============================================================================
# PAGE 4 : PRÉTRAITEMENT
# ==============================================================================
elif selected_page == "4. Prétraitement":
    st.title("Prétraitement et préparation des données")

    col_opt1, col_opt2 = st.columns(2)
    with col_opt1:
        drop_dup = st.checkbox("Supprimer les doublons exacts", value=True)
        impute_num = st.selectbox("Imputation numérique (SimpleImputer)", ["median", "mean"])
    with col_opt2:
        scale_num = st.checkbox("Standardiser les variables numériques (StandardScaler)", value=True)
        impute_cat = st.selectbox("Imputation catégorielle (SimpleImputer)", ["most_frequent", "constant"])

    # Exclusion par défaut des colonnes identifiants / fuite de données connues
    default_excluded = [c for c in ("id_client", "date_activation", "motif_resiliation", target_col) if c in df_clean.columns]
    available_features = [c for c in df_clean.columns if c != target_col]
    default_selected = [c for c in available_features if c not in default_excluded]

    selected_features = st.multiselect(
        "Variables explicatives sélectionnées (X)",
        available_features,
        default=default_selected,
    )

    if st.button("Appliquer le prétraitement"):
        df_c, actions = smart_clean_dataframe(df_raw, drop_duplicates=drop_dup)
        st.session_state["df_clean"] = df_c
        st.session_state["clean_actions"] = actions
        st.session_state["prep_config"] = {
            "feature_cols": selected_features,
            "impute_num": impute_num,
            "impute_cat": impute_cat,
            "scale_num": scale_num,
        }
        st.success("Prétraitement configuré et appliqué !")

    if "prep_config" not in st.session_state:
        st.session_state["prep_config"] = {
            "feature_cols": default_selected,
            "impute_num": impute_num,
            "impute_cat": impute_cat,
            "scale_num": scale_num,
        }

    st.subheader("Transformations effectuées")
    for act in st.session_state["clean_actions"]:
        st.markdown(f"- {act}")
    st.markdown(f"- Encodage catégoriel : `OneHotEncoder(handle_unknown='ignore')` dans le Pipeline.")
    st.markdown(f"- Imputation numérique : `{impute_num}` | Standardisation : `{scale_num}`.")

    st.subheader("Aperçu des données après nettoyage")
    st.dataframe(st.session_state["df_clean"].head(10), use_container_width=True)


# ==============================================================================
# PAGE 5 : MODÈLE
# ==============================================================================
elif selected_page == "5. Modèle":
    st.title("Modèle : Régression Logistique")
    st.markdown("L'algorithme utilisé est exclusivement **LogisticRegression** (`sklearn.linear_model.LogisticRegression`).")

    prep_cfg = st.session_state.get("prep_config", {})
    feature_cols = prep_cfg.get("feature_cols") or [
        c for c in df_clean.columns if c not in ("id_client", "date_activation", "motif_resiliation", target_col)
    ]

    c1, c2, c3 = st.columns(3)
    test_size = c1.slider("Taille du jeu de test", min_value=0.10, max_value=0.40, value=0.20, step=0.05)
    max_iter = c2.number_input("max_iter", min_value=100, max_value=5000, value=1000, step=100)
    balanced = c3.checkbox("class_weight = 'balanced'", value=True)

    st.markdown(f"**Variable cible (`y`) :** `{target_col}`")
    st.markdown(f"**Variables explicatives (`X`, {len(feature_cols)}) :** {', '.join(f'`{c}`' for c in feature_cols)}")

    if st.button("Entraîner la Régression Logistique"):
        if not feature_cols:
            st.error("Veuillez sélectionner au moins une variable explicative dans la page Prétraitement.")
        else:
            try:
                res = train_logistic_pipeline(
                    df_clean=df_clean,
                    feature_cols=feature_cols,
                    target_col=target_col,
                    test_size=test_size,
                    max_iter=int(max_iter),
                    balanced=balanced,
                    impute_strategy_num=prep_cfg.get("impute_num", "median"),
                    impute_strategy_cat=prep_cfg.get("impute_cat", "most_frequent"),
                    scale_numeric=prep_cfg.get("scale_num", True),
                )
                st.session_state["model_result"] = res
                st.success(f"Modèle entraîné sur {res['metrics']['n_train']} observations et testé sur {res['metrics']['n_test']} observations.")
            except Exception as exc:
                st.error(f"Erreur d'entraînement : {exc}")

    if st.session_state.get("model_result") is not None:
        res = st.session_state["model_result"]
        st.subheader("Aperçu des prédictions et probabilités (jeu de test)")
        le = res["label_encoder"]
        preview = res["X_test"].head(15).copy()
        preview["Réalité"] = le.inverse_transform(res["y_test"][:15])
        preview["Prédiction"] = le.inverse_transform(res["y_pred"][:15])
        preview[f"Probabilité ({res['classes'][res['pos_idx']]})"] = np.round(res["y_prob"][:15, res["pos_idx"]] * 100, 2)
        st.dataframe(preview, use_container_width=True)


# ==============================================================================
# PAGE 6 : ÉVALUATION
# ==============================================================================
elif selected_page == "6. ÉVALUATION" or selected_page == "6. Évaluation":
    st.title("Évaluation du modèle")

    res = st.session_state.get("model_result")
    if res is None:
        st.warning("Veuillez d'abord entraîner le modèle dans la page **5. Modèle**.")
    else:
        m = res["metrics"]
        c1, c2, c3, c4, c5 = st.columns(5)
        with c1:
            render_kpi("Accuracy", f"{m['accuracy']*100:.2f} %")
        with c2:
            render_kpi("Precision", f"{m['precision']*100:.2f} %")
        with c3:
            render_kpi("Recall", f"{m['recall']*100:.2f} %", "Prioritaire", accent=True)
        with c4:
            render_kpi("F1-score", f"{m['f1_score']*100:.2f} %")
        with c5:
            render_kpi("AUC", f"{m['roc_auc']:.4f}")

        col_cm, col_roc = st.columns(2)
        with col_cm:
            st.subheader("Matrice de confusion")
            fig, ax = plt.subplots(figsize=(5.5, 4.2))
            sns.heatmap(
                m["confusion_matrix"],
                annot=True,
                fmt="d",
                cmap="Blues",
                xticklabels=res["classes"],
                yticklabels=res["classes"],
                ax=ax,
            )
            ax.set_xlabel("Prédiction")
            ax.set_ylabel("Réalité")
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        with col_roc:
            st.subheader("Courbe ROC & Score AUC")
            fig, ax = plt.subplots(figsize=(5.5, 4.2))
            ax.plot(m["fpr"], m["tpr"], color="#2563eb", linewidth=2.5, label=f"AUC = {m['roc_auc']:.4f}")
            ax.plot([0, 1], [0, 1], linestyle="--", color="#94a3b8")
            ax.set_xlabel("Taux de faux positifs (FPR)")
            ax.set_ylabel("Taux de vrais positifs (Recall)")
            ax.legend()
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        with st.expander("Rapport de classification détaillé"):
            st.text(m["classification_report"])


# ==============================================================================
# PAGE 7 : PRÉDICTION
# ==============================================================================
elif selected_page == "7. Prédiction":
    st.title("Prédiction interactive")

    res = st.session_state.get("model_result")
    if res is None:
        st.warning("Veuillez d'abord entraîner le modèle dans la page **5. Modèle**.")
    else:
        st.markdown("Renseignez les caractéristiques ci-dessous puis cliquez sur **Effectuer la prédiction**.")
        feature_cols = res["feature_cols"]
        num_cols = res["num_cols"]

        user_input = {}
        with st.form("prediction_form"):
            cols = st.columns(3)
            for idx, col_name in enumerate(feature_cols):
                target_col_ui = cols[idx % 3]
                if col_name in num_cols:
                    series = df_clean[col_name].dropna()
                    median_val = float(series.median()) if not series.empty else 0.0
                    user_input[col_name] = target_col_ui.number_input(
                        col_name, value=round(median_val, 2)
                    )
                else:
                    options = sorted(df_clean[col_name].dropna().astype(str).unique().tolist())
                    if not options:
                        options = ["Inconnu"]
                    user_input[col_name] = target_col_ui.selectbox(col_name, options)

            submitted = st.form_submit_button("Effectuer la prédiction")

        if submitted:
            input_df = pd.DataFrame([user_input])[feature_cols]
            pred_idx = int(res["pipeline"].predict(input_df)[0])
            probs = res["pipeline"].predict_proba(input_df)[0]
            pred_label = str(res["label_encoder"].inverse_transform([pred_idx])[0])
            pos_prob_pct = float(probs[res["pos_idx"]] * 100.0)

            r1, r2 = st.columns(2)
            with r1:
                render_kpi("Classe prédite", pred_label, f"Cible : {target_col}", accent=True)
            with r2:
                render_kpi(
                    f"Probabilité ({res['classes'][res['pos_idx']]})",
                    f"{pos_prob_pct:.2f} %",
                    "Calculée par predict_proba()",
                )

            st.progress(min(max(pos_prob_pct / 100.0, 0.0), 1.0))
            st.info(
                f"Explication : selon les coefficients appris par la régression logistique sur vos données, "
                f"ce profil est classé **{pred_label}** avec une probabilité estimée de **{pos_prob_pct:.2f} %** "
                f"pour la classe `{res['classes'][res['pos_idx']]}`."
            )

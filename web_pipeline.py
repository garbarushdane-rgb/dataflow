"""Module générique de nettoyage, prétraitement, régression logistique et évaluation pour l'application Web."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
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
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler


def smart_clean_dataframe(df_raw: pd.DataFrame, drop_duplicates: bool = True) -> tuple[pd.DataFrame, list[str]]:
    """
    Nettoie un DataFrame CSV de manière générique (et gère les anomalies courantes
    comme les espaces, les montants avec 'FCFA', et les booléens oui/non).
    Retourne (df_clean, liste_transformations).
    """
    df = df_raw.copy()
    actions: list[str] = []

    if drop_duplicates:
        n_dup = int(df.duplicated().sum())
        if n_dup > 0:
            df = df.drop_duplicates().reset_index(drop=True)
            actions.append(f"Suppression de {n_dup} doublon(s) exact(s).")

    # Nettoyage des espaces sur les colonnes texte
    obj_cols = df.select_dtypes(include=["object", "string"]).columns
    for col in obj_cols:
        df[col] = df[col].astype("string").str.strip()

    # Traitement spécifique si les colonnes télécoms connues sont présentes
    if "departement" in df.columns:
        df["departement"] = df["departement"].str.title()
        actions.append("Uniformisation de la casse sur `departement`.")

    if "zone" in df.columns:
        df["zone"] = df["zone"].str.lower()

    if "type_offre" in df.columns:
        offre = (
            df["type_offre"]
            .str.lower()
            .str.replace("-", "", regex=False)
            .str.replace("é", "e", regex=False)
        )
        mapped = offre.map({"prepaye": "prépayé", "postpaye": "postpayé"})
        if mapped.notna().any():
            df["type_offre"] = mapped.fillna(df["type_offre"])
            actions.append("Harmonisation des modalités de `type_offre` (`prépayé` / `postpayé`).")

    if "depense_fcfa" in df.columns and df["depense_fcfa"].dtype == "string":
        df["depense_fcfa"] = pd.to_numeric(
            df["depense_fcfa"]
            .str.replace("FCFA", "", regex=False)
            .str.replace(" ", "", regex=False),
            errors="coerce",
        )
        actions.append("Conversion de `depense_fcfa` en format numérique.")

    for bool_col in ("mobile_money", "resilie"):
        if bool_col in df.columns:
            mapping = {"oui": "oui", "o": "oui", "1": "oui", "non": "non", "n": "non", "0": "non"}
            mapped = df[bool_col].str.lower().map(mapping)
            if mapped.notna().any():
                df[bool_col] = mapped
                actions.append(f"Normalisation booléenne (`oui`/`non`) sur `{bool_col}`.")

    if "age" in df.columns and pd.api.types.is_numeric_dtype(df["age"]):
        bad_age = (df["age"] <= 0) | (df["age"] > 100)
        if bad_age.any():
            df.loc[bad_age, "age"] = np.nan
            actions.append("Remplacement des âges aberrants (<= 0 ou > 100) par NaN.")

    if "data_mo" in df.columns and pd.api.types.is_numeric_dtype(df["data_mo"]):
        neg_data = df["data_mo"] < 0
        if neg_data.any():
            df.loc[neg_data, "data_mo"] = np.nan
            actions.append("Remplacement des valeurs négatives de `data_mo` par NaN.")
        ko_mask = df["data_mo"] > 200_000
        if ko_mask.any():
            df.loc[ko_mask, "data_mo"] = df.loc[ko_mask, "data_mo"] / 1024.0
            actions.append("Conversion des valeurs `data_mo` > 200 000 (Ko → Mo).")

    if not actions:
        actions.append("Nettoyage des espaces superflus sur les colonnes textuelles.")

    return df, actions


def detect_iqr_outliers(df: pd.DataFrame, numeric_cols: list[str]) -> pd.DataFrame:
    """Détecte les valeurs aberrantes sur chaque variable numérique selon la méthode IQR."""
    rows = []
    for col in numeric_cols:
        s = df[col].dropna()
        if s.empty:
            continue
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_out = int(((s < low) | (s > high)).sum())
        rows.append(
            {
                "Variable": col,
                "Borne inf": round(float(low), 2),
                "Borne sup": round(float(high), 2),
                "Valeurs aberrantes": n_out,
                "%": round((n_out / len(s)) * 100, 2),
            }
        )
    return pd.DataFrame(rows)


def train_logistic_pipeline(
    df_clean: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    test_size: float = 0.20,
    max_iter: int = 1000,
    balanced: bool = True,
    impute_strategy_num: str = "median",
    impute_strategy_cat: str = "most_frequent",
    scale_numeric: bool = True,
    random_state: int = 42,
) -> dict:
    """
    Entraîne une Régression Logistique Scikit-learn dans un Pipeline sans fuite de données.
    """
    df_valid = df_clean[df_clean[target_col].notna()].copy()
    if df_valid.empty:
        raise ValueError("Aucune observation valide disponible pour la variable cible sélectionnée.")

    X = df_valid[feature_cols].replace({pd.NA: None}).copy()
    y_raw = df_valid[target_col]

    # Encodage propre de la cible
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y_raw.astype(str))
    classes = label_encoder.classes_.tolist()

    if len(classes) < 2:
        raise ValueError("La variable cible doit contenir au moins 2 classes distinctes.")

    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in feature_cols if c not in num_cols]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    num_steps = [("imputer", SimpleImputer(strategy=impute_strategy_num))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    transformers = []
    if num_cols:
        transformers.append(("num", Pipeline(num_steps), num_cols))
    if cat_cols:
        cat_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy=impute_strategy_cat)),
                ("encoder", OneHotEncoder(handle_unknown="ignore")),
            ]
        )
        transformers.append(("cat", cat_pipe, cat_cols))

    preprocessor = ColumnTransformer(transformers=transformers)
    clf = LogisticRegression(
        max_iter=max_iter,
        class_weight="balanced" if balanced else None,
        random_state=random_state,
    )

    pipeline = Pipeline([("preprocessor", preprocessor), ("classifier", clf)])
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)

    is_binary = len(classes) == 2
    avg_mode = "binary" if is_binary else "weighted"
    pos_label = 1 if is_binary else None

    # Si binaire, détecter l'index de la classe positive ('oui' si présent, sinon 1)
    pos_idx = 1
    if is_binary and "oui" in [str(c).lower() for c in classes]:
        pos_idx = [str(c).lower() for c in classes].index("oui")

    if is_binary:
        prec = float(precision_score(y_test, y_pred, pos_label=pos_idx, zero_division=0))
        rec = float(recall_score(y_test, y_pred, pos_label=pos_idx, zero_division=0))
        f1 = float(f1_score(y_test, y_pred, pos_label=pos_idx, zero_division=0))
        auc_val = float(roc_auc_score(y_test == pos_idx, y_prob[:, pos_idx]))
        fpr, tpr, _ = roc_curve(y_test == pos_idx, y_prob[:, pos_idx])
    else:
        prec = float(precision_score(y_test, y_pred, average="weighted", zero_division=0))
        rec = float(recall_score(y_test, y_pred, average="weighted", zero_division=0))
        f1 = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))
        auc_val = float(roc_auc_score(y_test, y_prob, multi_class="ovr", average="weighted"))
        fpr, tpr = np.array([0.0, 1.0]), np.array([0.0, 1.0])

    return {
        "pipeline": pipeline,
        "label_encoder": label_encoder,
        "classes": classes,
        "is_binary": is_binary,
        "pos_idx": pos_idx,
        "feature_cols": feature_cols,
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "X_test": X_test,
        "y_test": y_test,
        "y_pred": y_pred,
        "y_prob": y_prob,
        "metrics": {
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "precision": prec,
            "recall": rec,
            "f1_score": f1,
            "roc_auc": auc_val,
            "confusion_matrix": confusion_matrix(y_test, y_pred),
            "classification_report": classification_report(y_test, y_pred, target_names=[str(c) for c in classes]),
            "fpr": fpr,
            "tpr": tpr,
            "n_train": len(X_train),
            "n_test": len(X_test),
        },
    }

"""Moteur xG prédictif (interface du Membre 2).

``predict_xg(features)`` est le SEUL point d'appel utilisé par le dashboard.

- Si ``artifacts/best_xg_model.pkl`` existe (pipeline scikit-learn du Membre 2),
  il est chargé et utilisé tel quel.
- Sinon, trois modèles de démonstration (Logistic Regression, Random Forest,
  Gradient Boosting) sont entraînés à la volée sur les données chargées, afin
  que la page « xG Lab » reste fonctionnelle.
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from core.data import SITUATIONS, shot_geometry

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "artifacts" / "best_xg_model.pkl"

NUMERIC = ["distance", "angle", "is_header"]
CATEGORICAL = ["situation", "lastAction"]
FEATURES = NUMERIC + CATEGORICAL


def _pipeline(estimator) -> Pipeline:
    pre = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    return Pipeline([("prep", pre), ("model", estimator)])


@st.cache_resource(show_spinner="Entraînement des modèles xG…")
def get_models(_shots: pd.DataFrame, data_key: str):
    """Entraîne / charge les modèles. ``data_key`` sert de clé de cache."""
    shots = _shots
    X = shots[FEATURES].copy()
    X["lastAction"] = X["lastAction"].fillna("None")
    y = shots["is_goal"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

    candidates = {
        "Logistic Regression": _pipeline(LogisticRegression(max_iter=1000)),
        "Random Forest": _pipeline(RandomForestClassifier(n_estimators=300, min_samples_leaf=12,
                                                          random_state=42, n_jobs=-1)),
        "Gradient Boosting": _pipeline(GradientBoostingClassifier(n_estimators=200, max_depth=2,
                                                                  learning_rate=0.05, random_state=42)),
    }
    rows = []
    for name, model in candidates.items():
        model.fit(X_tr, y_tr)
        p = model.predict_proba(X_te)[:, 1]
        rows.append({"Modèle": name, "ROC AUC": roc_auc_score(y_te, p),
                     "Brier": brier_score_loss(y_te, p), "Log loss": log_loss(y_te, p)})
    # Référence : xG fournisseur (Understat) sur le même jeu de test
    ref = shots.loc[X_te.index, "xG"].clip(1e-4, 1 - 1e-4)
    rows.append({"Modèle": "Référence xG source", "ROC AUC": roc_auc_score(y_te, ref),
                 "Brier": brier_score_loss(y_te, ref), "Log loss": log_loss(y_te, ref)})
    metrics = pd.DataFrame(rows)

    external = None
    if MODEL_PATH.exists():
        try:
            external = joblib.load(MODEL_PATH)
        except Exception as exc:  # pragma: no cover - dépend de l'artefact
            st.warning(f"best_xg_model.pkl n'a pas pu être chargé ({exc}). Modèles de démo utilisés.")
    best = metrics.iloc[:3].sort_values("Log loss").iloc[0]["Modèle"]
    return {"models": candidates, "metrics": metrics, "best": best, "external": external,
            "test": (X_te, y_te)}


def build_features(x: float, y: float, situation: str = "OpenPlay", shot_type: str = "RightFoot",
                   last_action: str = "Pass", minute: int = 45) -> pd.DataFrame:
    """Construit une ligne de features compatible avec les modèles de démo ET le modèle M2."""
    d, a = shot_geometry(x, y)
    dx = (1.0 - float(x)) * 105.0
    dy = (float(y) - 0.5) * 68.0
    return pd.DataFrame([{
        "x": float(x),
        "y": float(y),
        "dX": dx,
        "dY": dy,
        "distance": float(d),
        "angle": float(a),
        "minute": int(minute),
        "is_header": int(shot_type == "Head"),
        "situation": situation,
        "shot_type": shot_type,
        "lastAction": last_action or "None",
        "last_action": last_action or "None",
    }])


def _align_for_external(features: pd.DataFrame, model) -> pd.DataFrame:
    """Complète les colonnes éventuellement attendues par le pipeline de M2."""
    df = features.copy()
    if "last_action" not in df.columns and "lastAction" in df.columns:
        df["last_action"] = df["lastAction"]
    if "shot_type" not in df.columns and "is_header" in df.columns:
        df["shot_type"] = np.where(df["is_header"] == 1, "Head", "RightFoot")
    if "minute" not in df.columns:
        df["minute"] = 45
    if "x" not in df.columns:
        df["x"] = 0.85
    if "y" not in df.columns:
        df["y"] = 0.50
    if "dX" not in df.columns:
        df["dX"] = (1.0 - df["x"]) * 105.0
    if "dY" not in df.columns:
        df["dY"] = (df["y"] - 0.5) * 68.0
    if hasattr(model, "feature_names_in_"):
        expected = list(model.feature_names_in_)
        for col in expected:
            if col not in df.columns:
                df[col] = 0
        return df[expected]
    return df


def predict_xg(features: pd.DataFrame, bundle: dict, model_name: str | None = None) -> np.ndarray:
    """Estimation xG pour chaque ligne de ``features``.

    Priorité : modèle externe du Membre 2 > modèle demandé > meilleur modèle de démo.
    """
    if bundle.get("external") is not None and model_name in (None, "best_xg_model.pkl"):
        model = bundle["external"]
        aligned = _align_for_external(features, model)
        if hasattr(model, "predict_proba"):
            return model.predict_proba(aligned)[:, 1]
        return np.clip(model.predict(aligned), 0.0, 1.0)

    name = model_name if model_name in bundle["models"] else bundle["best"]
    return bundle["models"][name].predict_proba(features[FEATURES])[:, 1]


def xg_surface(bundle: dict, model_name: str, situation: str, shot_type: str, last_action: str,
               step: float = 1.5) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Grille xG sur la moitié offensive (pour la carte « xG landscape »)."""
    xs = np.arange(0.75, 68, step)            # largeur (m)
    ys = np.arange(70, 104.5, step)           # longueur (m)
    gx, gy = np.meshgrid(xs, ys)
    X = gy.ravel() / 105.0
    Y = gx.ravel() / 68.0
    d, a = shot_geometry(X, Y)
    feats = pd.DataFrame({
        "x": X,
        "y": Y,
        "dX": (1.0 - X) * 105.0,
        "dY": (Y - 0.5) * 68.0,
        "distance": d,
        "angle": a,
        "minute": 45,
        "is_header": int(shot_type == "Head"),
        "situation": situation,
        "shot_type": shot_type,
        "lastAction": last_action,
        "last_action": last_action,
    })
    z = predict_xg(feats, bundle, model_name).reshape(gx.shape)
    return xs, ys, z


__all__ = ["FEATURES", "SITUATIONS", "get_models", "predict_xg", "build_features", "xg_surface"]
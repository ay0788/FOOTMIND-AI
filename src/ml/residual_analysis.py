"""Diagnostics on predictions made for held-out training fixtures."""

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GroupKFold


def grouped_folds(X, y, groups, n_splits):
    """Materialize and check the partitions before fitting any estimator."""
    folds = list(GroupKFold(n_splits=n_splits).split(X, y, groups))
    coverage = np.zeros(len(X), dtype=int)
    for train, validation in folds:
        if set(groups.iloc[train]) & set(groups.iloc[validation]):
            raise ValueError("A fixture crosses the training/validation boundary")
        coverage[validation] += 1
    if not np.all(coverage == 1):
        raise ValueError("Each shot must be validated exactly once")
    return folds


def residual_predictions(estimator, X, y, groups, folds):
    """Fit the frozen reference separately in each outer fold."""
    parts = []
    for fold, (train, validation) in enumerate(folds, 1):
        model = clone(estimator).fit(X.iloc[train], y.iloc[train])
        observed = X.iloc[validation].copy()
        observed["fixture_id"] = groups.iloc[validation]
        observed["fold"] = fold
        observed["target"] = y.iloc[validation]
        observed["prediction"] = model.predict(observed[X.columns])
        observed["residual"] = observed["prediction"] - observed["target"]
        parts.append(observed)
    return pd.concat(parts).sort_index()


def summarize_residuals(oof):
    """Quantify error, support and consistency for descriptive OOF segments."""
    data = oof.copy()
    data["distance_band"] = pd.cut(data["distance"], [-np.inf, 10, 18, 25, np.inf])
    data["angle_band"] = pd.cut(data["angle"], [-np.inf, 15, 35, 60, np.inf])
    data["prediction_band"] = pd.cut(
        data["prediction"], [-np.inf, .05, .15, .35, .60, np.inf]
    )
    data["absolute_error"] = data["residual"].abs()
    data["squared_error"] = data["residual"] ** 2
    rows = []
    for feature in ("distance_band", "angle_band", "prediction_band",
                    "situation", "shot_type", "last_action"):
        for segment, shots in data.groupby(feature, observed=True, dropna=False):
            fold_bias = shots.groupby("fold")["residual"].mean()
            rows.append({
                "feature": feature,
                "segment": str(segment),
                "shots": len(shots),
                "fixtures": shots["fixture_id"].nunique(),
                "bias": shots["residual"].mean(),
                "mae": shots["absolute_error"].mean(),
                "rmse": np.sqrt(shots["squared_error"].mean()),
                "sse_share": shots["squared_error"].sum() / data["squared_error"].sum(),
                "positive_bias_folds": int((fold_bias > 0).sum()),
                "negative_bias_folds": int((fold_bias < 0).sum()),
            })
    return pd.DataFrame(rows)

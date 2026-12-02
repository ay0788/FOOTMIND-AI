"""Training-only nested comparisons for the FootMind xG experiments."""

import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import sklearn
from scipy.special import expit, logit
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, ParameterSampler
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, SplineTransformer

from src.ml.residual_analysis import grouped_folds, residual_predictions, summarize_residuals
from src.ml.train_models import CAT, FEATURES, RANDOM_STATE, ROOT, load_data, preprocessing, split_data


REFERENCE = {
    "min_samples_leaf": 1, "min_samples_split": 2, "max_depth": 2,
    "learning_rate": 0.1, "n_estimators": 100, "subsample": 1.0,
}
MINIMUM_GAIN = 0.01
CLOSE_DISTANCE = 10
LOGIT_EPSILON = 1e-4
EXPERIMENTAL_MODELS = Path("reports/performance_optimization/experimental_models")


def configurations():
    """Include controls and a fixed sample of joint regularization settings."""
    controls = [REFERENCE.copy()]
    for changes in (
        {"min_samples_leaf": 5}, {"min_samples_leaf": 12},
        {"min_samples_split": 20}, {"max_depth": 1}, {"max_depth": 3},
        {"subsample": .8}, {"learning_rate": .05, "n_estimators": 200},
    ):
        controls.append({**REFERENCE, **changes})
    sample = ParameterSampler({
        "min_samples_leaf": [1, 3, 6, 12],
        "min_samples_split": [2, 12, 24],
        "max_depth": [1, 2, 3],
        "learning_rate": [.03, .05, .075, .1],
        "n_estimators": [75, 125, 175, 250],
        "subsample": [.75, .9, 1.0],
    }, n_iter=16, random_state=RANDOM_STATE)
    return controls + [params for params in sample if params not in controls]


def historical_partition(root=ROOT):
    _, features, target, groups = load_data(root / "data/processed/football_shots.csv")
    training, reserved = split_data(features, target, groups)
    if len(features) != 1500 or set(groups.iloc[training]) & set(groups.iloc[reserved]):
        raise ValueError("Unexpected dataset size or overlapping fixtures")
    return features, target, groups, training, reserved


def training_data(root=ROOT):
    features, target, groups, training, _ = historical_partition(root)
    return features.iloc[training], target.iloc[training], groups.iloc[training]


def pipeline(params):
    return Pipeline([
        ("preprocessor", preprocessing()),
        ("model", GradientBoostingRegressor(random_state=RANDOM_STATE, **params)),
    ])


def scores(target, prediction):
    return {
        "rmse": root_mean_squared_error(target, prediction),
        "mae": mean_absolute_error(target, prediction),
        "r2": r2_score(target, prediction),
    }


def fit_search(X, y, groups, candidates, inner_splits):
    folds = grouped_folds(X, y, groups, inner_splits)
    grid = [{f"model__{key}": [value] for key, value in params.items()}
            for params in candidates]
    search = GridSearchCV(
        pipeline(REFERENCE), grid, cv=folds, refit=False, n_jobs=1,
        scoring={"rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error",
                 "r2": "r2"}, error_score="raise",
    ).fit(X, y)
    results = search.cv_results_
    table = pd.DataFrame({
        "config": np.arange(len(candidates)),
        "rmse": -results["mean_test_rmse"],
        "mae": -results["mean_test_mae"],
        "r2": results["mean_test_r2"],
    })
    best = int(table["rmse"].idxmin())
    return best, table


def paired_interval(predictions, draws=4000):
    """Resample fixtures, preserving the pairing and all shots in each fixture."""
    errors = predictions.assign(
        reference_sse=(predictions["prediction"] - predictions["target"]) ** 2,
        candidate_sse=(predictions["candidate"] - predictions["target"]) ** 2,
    )
    totals = errors.groupby("fixture_id").agg(
        count=("target", "size"), reference=("reference_sse", "sum"),
        candidate=("candidate_sse", "sum"),
    ).to_numpy()
    rng = np.random.default_rng(RANDOM_STATE)
    sampled = rng.integers(len(totals), size=(draws, len(totals)))
    count, reference, candidate = totals[sampled].sum(axis=1).T
    delta = np.sqrt(candidate / count) - np.sqrt(reference / count)
    return np.quantile(delta, [.025, .975])


def evaluate(X, y, groups, outer_splits=5, inner_splits=4, candidates=None):
    """Compare a fixed reference with the search procedure on identical folds."""
    if list(X.columns) != FEATURES or not X.index.equals(y.index) or not X.index.equals(groups.index):
        raise ValueError("Unexpected predictors or misaligned shot indices")
    candidates = configurations() if candidates is None else candidates
    if candidates[0] != REFERENCE:
        raise ValueError("Configuration 0 must be the historical reference")
    folds = grouped_folds(X, y, groups, outer_splits)
    oof = residual_predictions(pipeline(REFERENCE), X, y, groups, folds)
    oof["candidate"] = np.nan
    fold_rows, inner_rows = [], []
    for fold, (train, validation) in enumerate(folds, 1):
        X_train, y_train = X.iloc[train], y.iloc[train]
        X_valid, y_valid = X.iloc[validation], y.iloc[validation]
        best, inner = fit_search(X_train, y_train, groups.iloc[train], candidates, inner_splits)
        inner_rows.append(inner.assign(outer_fold=fold))
        for label, config in (("reference", 0), ("candidate", best)):
            model = pipeline(candidates[config]).fit(X_train, y_train)
            prediction = model.predict(X_valid)
            if label == "candidate":
                oof.loc[X_valid.index, "candidate"] = prediction
            else:
                np.testing.assert_allclose(prediction, oof.loc[X_valid.index, "prediction"])
            fold_rows.append({
                "fold": fold, "model": label, "config": config, "shots": len(validation),
                "fixtures": groups.iloc[validation].nunique(),
                **scores(y_valid, prediction),
                "train_rmse": root_mean_squared_error(y_train, model.predict(X_train)),
            })
    fold_scores = pd.DataFrame(fold_rows)
    summary = fold_scores.groupby("model")[["rmse", "mae", "r2", "train_rmse"]].mean()
    summary["rmse_std"] = fold_scores.groupby("model")["rmse"].std(ddof=0)
    for label, column in (("reference", "prediction"), ("candidate", "candidate")):
        summary.loc[label, "pooled_rmse"] = root_mean_squared_error(oof["target"], oof[column])
        summary.loc[label, "out_of_range"] = (~oof[column].between(0, 1)).sum()
    gain = 1 - summary.loc["candidate", "rmse"] / summary.loc["reference", "rmse"]
    low, high = paired_interval(oof)
    decision = pd.DataFrame([{
        "rmse_improvement_pct": 100 * gain,
        "pooled_rmse_delta_ci_low": low, "pooled_rmse_delta_ci_high": high,
        "minimum_improvement_pct": 100 * MINIMUM_GAIN,
        "candidate_supported": bool(gain >= MINIMUM_GAIN and high < 0
                                    and summary.loc["candidate", "mae"] <= summary.loc["reference", "mae"]),
    }])
    return {
        "configurations": pd.DataFrame(candidates).rename_axis("config").reset_index(),
        "inner_scores": pd.concat(inner_rows, ignore_index=True),
        "fold_scores": fold_scores, "summary": summary.reset_index(),
        "decision": decision, "oof": oof, "residual_segments": summarize_residuals(oof),
    }


def stable_logit(target):
    return logit(np.clip(target, LOGIT_EPSILON, 1 - LOGIT_EPSILON))


class FractionalLogit(RegressorMixin, BaseEstimator):
    """Fit a bounded conditional mean by fractional Bernoulli cross-entropy."""

    def __init__(self, C=1.0):
        self.C = C

    def fit(self, X, y):
        y = np.asarray(y)
        if not np.all(np.isfinite(y) & (y >= 0) & (y <= 1)):
            raise ValueError("Fractional targets must be finite and in [0, 1]")
        self.model_ = LogisticRegression(C=self.C, max_iter=1000)
        self.model_.fit(
            np.concatenate([X, X]), np.repeat([0, 1], len(y)),
            sample_weight=np.concatenate([1 - y, y]),
        )
        return self

    def predict(self, X):
        return self.model_.predict_proba(X)[:, 1]


def geometry_interaction(frame):
    """One distance-by-angle term, centered at fixed physical reference values."""
    distance = (frame["distance"].to_numpy() - CLOSE_DISTANCE) / 10
    angle = (frame["angle"].to_numpy() - 35) / 35
    return (distance * angle).reshape(-1, 1)


def scale_minute(frame):
    return frame / 90


def smooth_pipeline(knots, strength, link, interaction):
    """Use low-dimensional additive bases with a common categorical adjustment."""
    terms = [
        ("geometry", SplineTransformer(n_knots=knots, degree=2, knots="quantile",
                                       extrapolation="constant", include_bias=False),
         ["distance", "angle"]),
        ("minute", FunctionTransformer(scale_minute), ["minute"]),
        ("categories", Pipeline([
            ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), CAT),
    ]
    if interaction:
        terms.append(("interaction", FunctionTransformer(geometry_interaction), ["distance", "angle"]))
    regressor = Ridge(alpha=strength)
    if link == "fractional":
        regressor = FractionalLogit(C=strength)
    elif link == "logit":
        regressor = TransformedTargetRegressor(
            regressor=regressor, func=stable_logit, inverse_func=expit, check_inverse=False,
        )
    return Pipeline([("terms", ColumnTransformer(terms)), ("model", regressor)])


def smooth_configurations():
    rows = []
    for model, link, interaction, penalties, weights in (
        ("splines", "identity", False, (.1, 1, 10), (1.,)),
        ("gam_fractional", "fractional", False, (.1, 1, 10), (1.,)),
        ("target_logit", "logit", False, (.1, 1, 10), (1.,)),
        ("geometry_interaction", "identity", True, (.1, 1, 10), (1.,)),
        ("close_weighting", "identity", False, (.1, 1, 10), (1.25, 1.5)),
    ):
        for knots in (3, 5):
            for strength in penalties:
                for weight in weights:
                    rows.append({"model": model, "link": link, "knots": knots,
                                 "strength": strength, "interaction": interaction,
                                 "close_weight": weight})
    return pd.DataFrame(rows).rename_axis("config").reset_index()


def fit_smooth(config, X, y):
    model = smooth_pipeline(config.knots, config.strength, config.link, config.interaction)
    if config.close_weight == 1:
        return model.fit(X, y)
    weights = np.where(X["distance"] < CLOSE_DISTANCE, config.close_weight, 1.)
    return model.fit(X, y, model__sample_weight=weights)


def evaluate_smooth(X, y, groups, phase_one_folds, outer_splits=5, inner_splits=4):
    """Select within each smooth family, scoring every fit on the original scale."""
    if list(X.columns) != FEATURES or not X.index.is_unique or not X.index.equals(y.index) or not X.index.equals(groups.index):
        raise ValueError("Unexpected predictors or misaligned shot indices")
    configs = smooth_configurations()
    prior = phase_one_folds.set_index(["fold", "model"])
    predictions, fold_rows, selection = [], [], []
    for fold, (train, valid) in enumerate(grouped_folds(X, y, groups, outer_splits), 1):
        X_train, y_train = X.iloc[train], y.iloc[train]
        X_valid, y_valid = X.iloc[valid], y.iloc[valid]
        inner = grouped_folds(X_train, y_train, groups.iloc[train], inner_splits)
        oof = pd.DataFrame({"target": y_valid, "fixture_id": groups.iloc[valid],
                            "distance": X_valid["distance"], "fold": fold})
        fitted = {}
        for label, old_label in (("gb_original", "reference"), ("gb_regularized", "candidate")):
            config_id = int(prior.loc[(fold, old_label), "config"])
            fitted[label] = (config_id, pipeline(configurations()[config_id]).fit(X_train, y_train))
        for label, options in configs.groupby("model", sort=False):
            ranked = []
            for option in options.itertuples(index=False):
                rmse = [
                    root_mean_squared_error(
                        y_train.iloc[b],
                        fit_smooth(option, X_train.iloc[a], y_train.iloc[a]).predict(X_train.iloc[b]),
                    )
                    for a, b in inner
                ]
                ranked.append((float(np.mean(rmse)), option.config, option))
                selection.append({"fold": fold, "model": label, "config": option.config,
                                  "inner_rmse": np.mean(rmse)})
            _, config_id, best = min(ranked)
            fitted[label] = (config_id, fit_smooth(best, X_train, y_train))
        for label, (config_id, model) in fitted.items():
            oof[label] = model.predict(X_valid)
            # This pins both controls to the phase-one partitions and selections.
            if label in ("gb_original", "gb_regularized"):
                old_label = "reference" if label == "gb_original" else "candidate"
                np.testing.assert_allclose(
                    root_mean_squared_error(y_valid, oof[label]), prior.loc[(fold, old_label), "rmse"],
                    rtol=0, atol=1e-10,
                )
            for zone, rows in zone_frames(oof):
                fold_rows.append({"fold": fold, "model": label, "config": config_id, "zone": zone,
                                  "shots": len(rows), "fixtures": rows["fixture_id"].nunique(),
                                  **scores(rows["target"], rows[label])})
        predictions.append(oof)
    return phase_two_tables(pd.concat(predictions).sort_index(), pd.DataFrame(fold_rows),
                            configs, pd.DataFrame(selection))


def zone_frames(data):
    distance = data["distance"]
    return (
        ("all", data),
        ("<10 m", data[distance < CLOSE_DISTANCE]),
        ("10–18 m", data[distance.between(CLOSE_DISTANCE, 18)]),
        (">18 m", data[distance > 18]),
    )


def phase_two_tables(oof, folds, configs, selection):
    metrics = ["rmse", "mae", "r2"]
    grouped = folds.groupby(["zone", "model"], sort=False)
    summary = grouped[metrics].mean().reset_index()
    summary["fold_rmse_std"] = grouped["rmse"].std(ddof=0).to_numpy()
    rows = []
    for zone, data in zone_frames(oof):
        for label in folds["model"].unique():
            pair = data.rename(columns={"gb_original": "prediction"}).assign(candidate=data[label])
            low, high = paired_interval(pair)
            model_rmse = root_mean_squared_error(data["target"], data[label])
            reference_rmse = root_mean_squared_error(data["target"], data["gb_original"])
            delta_squared = (data[label] - data["target"]) ** 2 - (data["gb_original"] - data["target"]) ** 2
            match_delta = delta_squared.groupby(data["fixture_id"]).mean()
            rows.append({"zone": zone, "model": label, "shots": len(data), "fixtures": len(match_delta),
                         "pooled_rmse": model_rmse, "pooled_rmse_delta": model_rmse - reference_rmse,
                         "delta_ci_low": low, "delta_ci_high": high,
                         "fixtures_improved": int((match_delta < 0).sum()),
                         "fixtures_tied": int((match_delta == 0).sum()),
                         "fixture_mean_mse_delta": match_delta.mean(),
                         "out_of_range": int((~data[label].between(0, 1)).sum())})
    return {"summary": summary.merge(pd.DataFrame(rows), on=["zone", "model"], validate="one_to_one"),
            "fold_scores": folds, "configurations": configs, "inner_scores": selection, "oof": oof}


def fractional_convergence(candidate, X, y):
    """Verify the gradient of the averaged, penalized fractional loss."""
    model = candidate.named_steps["model"].model_
    design = candidate.named_steps["terms"].transform(X)
    beta = model.coef_[0]
    eta = design @ beta + model.intercept_[0]
    residual = expit(eta) - np.asarray(y)
    penalty = 1 / (model.C * len(y))
    gradient = design.T @ residual / len(y) + penalty * beta
    loss = np.mean(np.logaddexp(0, eta) - y * eta) + penalty * np.dot(beta, beta) / 2
    return {
        "solver": model.solver, "iterations": int(model.n_iter_[0]), "max_iterations": model.max_iter,
        "solver_tolerance": model.tol, "penalized_loss": float(loss),
        "gradient_inf_norm": float(max(abs(gradient).max(), abs(residual.mean()))),
    }


def freeze_gam(root=ROOT):
    """Persist the training-only selection and fitted model before test evaluation."""
    archive = root / EXPERIMENTAL_MODELS
    model_path = archive / "gam_xg_candidate.pkl"
    metrics_path = archive / "gam_metrics.json"
    if model_path.exists() or metrics_path.exists():
        raise FileExistsError("The final candidate is already frozen")
    X, y, groups = training_data(root)
    folds = grouped_folds(X, y, groups, 5)
    options = smooth_configurations().loc[lambda table: table["model"].eq("gam_fractional")]
    selection = []
    for option in options.itertuples(index=False):
        fold_scores = [
            scores(y.iloc[b], fit_smooth(option, X.iloc[a], y.iloc[a]).predict(X.iloc[b]))
            for a, b in folds
        ]
        selection.append({"config": option.config, "knots": option.knots, "C": option.strength,
                          "fold_scores": fold_scores, **pd.DataFrame(fold_scores).mean().to_dict()})
    best = min(selection, key=lambda row: (row["rmse"], row["config"]))
    candidate = smooth_pipeline(best["knots"], best["C"], "fractional", False)
    elapsed = perf_counter()
    candidate.fit(X, y)
    elapsed = perf_counter() - elapsed
    convergence = fractional_convergence(candidate, X, y)
    if (convergence["iterations"] >= convergence["max_iterations"]
            or convergence["gradient_inf_norm"] > convergence["solver_tolerance"]):
        raise RuntimeError(f"Convergence check failed: {convergence}")
    baseline_start = perf_counter()
    baseline_refit = pipeline(REFERENCE).fit(X, y)
    baseline_seconds = perf_counter() - baseline_start
    baseline = joblib.load(root / "models/best_xg_model.pkl")
    np.testing.assert_allclose(baseline.predict(X), baseline_refit.predict(X), rtol=0, atol=1e-12)
    encoder = candidate.named_steps["terms"].named_transformers_["categories"].named_steps["encoder"]
    categories = {name: values.tolist() for name, values in zip(CAT, encoder.categories_)}
    baseline_metadata = json.loads((root / "models/metrics.json").read_text(encoding="utf-8"))
    if categories != baseline_metadata["categories"]:
        raise ValueError("The candidate vocabulary differs from the production input contract")
    metadata = {
        "best_model": "GAM fractionnaire", "target": "understat_xg", "features": FEATURES,
        "used_features": ["distance", "angle", "minute", *CAT], "categories": categories,
        "sklearn_version": sklearn.__version__, "random_state": RANDOM_STATE,
        "train_shots": len(X), "train_matches": groups.nunique(),
        "minute_min": int(X["minute"].min()), "minute_max": int(X["minute"].max()),
        "selected_configuration": best, "selection_cv": selection, "convergence": convergence,
        "train_seconds": {"gb_original_refit": baseline_seconds, "gam_final": elapsed},
        "decision_rule": {"minimum_rmse_improvement_pct": 100 * MINIMUM_GAIN,
                          "required_on_raw_and_clipped": True,
                          "mae_must_not_increase": True, "paired_ci_must_exclude_zero": True},
    }
    archive.mkdir(parents=True, exist_ok=True)
    with model_path.open("xb") as stream:
        joblib.dump(candidate, stream)
    reloaded = joblib.load(model_path)
    difference = np.max(np.abs(candidate.predict(X) - reloaded.predict(X)))
    np.testing.assert_allclose(difference, 0, rtol=0, atol=1e-12)
    metadata["serialization_training_max_abs_delta"] = float(difference)
    with metrics_path.open("x", encoding="utf-8") as stream:
        json.dump(metadata, stream, ensure_ascii=False, indent=2, allow_nan=False)
    return metadata


def benchmark_inference(model, inputs):
    """Measure model.predict, including pipeline preprocessing, after warm-up."""
    measurements = {}
    for name, rows in (("one_shot", inputs.iloc[:1]), ("batch", inputs)):
        model.predict(rows)
        durations = []
        for _ in range(41):
            start = perf_counter()
            model.predict(rows)
            durations.append(1000 * (perf_counter() - start))
        measurements[name] = float(np.median(durations))
    return measurements


def final_test_comparison(root=ROOT):
    """Run the frozen pair once on the historical holdout and extend its metadata."""
    from unittest.mock import patch
    from src.ml.predict import predict_xg

    archive = root / EXPERIMENTAL_MODELS
    metadata_path = archive / "gam_metrics.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if "historical_test" in metadata:
        raise FileExistsError("Final metrics already exist; read the saved comparison")
    candidate_path = archive / "gam_xg_candidate.pkl"
    baseline_path = root / "models/best_xg_model.pkl"
    candidate = joblib.load(candidate_path)
    baseline = joblib.load(baseline_path)

    # The production callable is exercised with the reloaded artifact in this process only.
    scenarios = [
        {"x": .9, "y": .5, "minute": 60, "situation": "OpenPlay", "shot_type": "RightFoot"},
        {"x": .9, "y": .48, "minute": 90, "situation": "FromCorner", "shot_type": "Head",
         "last_action": "Cross"},
        {"x": 1., "y": .5, "minute": 0, "situation": "OpenPlay", "shot_type": "LeftFoot",
         "last_action": "Goal"},
    ]
    with patch("src.ml.predict.load_model", return_value=(candidate, metadata)):
        integration_predictions = [predict_xg(shot) for shot in scenarios]
        np.testing.assert_allclose(
            [integration_predictions[0], integration_predictions[2]],
            [predict_xg({**scenarios[index], "last_action": "Unknown"}) for index in (0, 2)],
        )
    if not all(0 <= value <= 1 for value in integration_predictions):
        raise ValueError("Invalid integration prediction")

    X, y, groups, _, holdout = historical_partition(root)
    X_test, y_test, test_groups = X.iloc[holdout], y.iloc[holdout], groups.iloc[holdout]
    if (len(X_test), test_groups.nunique()) != (320, 74):
        raise ValueError("The historical holdout changed")
    original, gam = baseline.predict(X_test), candidate.predict(X_test)
    if not np.isfinite([original, gam]).all():
        raise ValueError("Non-finite prediction in the final comparison")
    saved = json.loads((root / "models/metrics.json").read_text(encoding="utf-8"))["test_metrics"]
    for metric, value in scores(y_test, original).items():
        np.testing.assert_allclose(value, saved[metric.upper()], rtol=0, atol=1e-12)
    data = X_test[["distance", "situation"]].assign(target=y_test, fixture_id=test_groups)
    results, intervals = [], []
    for variant, reference, prediction in (
        ("raw", original, gam), ("clipped", original.clip(0, 1), gam.clip(0, 1)),
    ):
        predictions = data.assign(prediction=reference, candidate=prediction)
        for label, frame in (*zone_frames(predictions), *predictions.groupby("situation", sort=True)):
            for model_name, column in (("gb_original", "prediction"), ("gam_final", "candidate")):
                actual, point = frame["target"], frame[column]
                current = scores(actual, point)
                if len(frame) < 2 or actual.nunique() < 2:
                    current["r2"] = None
                results.append({"variant": variant, "segment": label, "model": model_name,
                                "shots": len(frame), "matches": frame["fixture_id"].nunique(),
                                "outside_bounds": int((~point.between(0, 1)).sum()), **current})
        ref_rmse = root_mean_squared_error(y_test, reference)
        gam_rmse = root_mean_squared_error(y_test, prediction)
        low, high = paired_interval(predictions)
        intervals.append({"variant": variant, "gam_minus_gb_rmse": gam_rmse - ref_rmse,
                          "rmse_gain_pct": 100 * (1 - gam_rmse / ref_rmse),
                          "ci_95_low": float(low), "ci_95_high": float(high),
                          "mae_delta": mean_absolute_error(y_test, prediction)
                          - mean_absolute_error(y_test, reference)})
    metadata["historical_test"] = {
        "shots": len(X_test), "matches": test_groups.nunique(), "metrics": results,
        "paired_fixture_bootstrap": intervals, "bootstrap_draws": 4000,
        "prediction_time_median_ms": {"gb_original": benchmark_inference(baseline, X_test),
                                      "gam_final": benchmark_inference(candidate, X_test)},
        "serialized_bytes": {"gb_original": baseline_path.stat().st_size,
                             "gam_final": candidate_path.stat().st_size},
        "integration_predictions": integration_predictions,
    }
    metadata["recommendation"] = "ADOPT GAM" if all(
        row["rmse_gain_pct"] >= 100 * MINIMUM_GAIN and row["ci_95_high"] < 0 and row["mae_delta"] <= 0
        for row in intervals
    ) else "KEEP BASELINE"
    metadata["test_metrics"] = {
        row["variant"]: {metric: row[metric] for metric in ("rmse", "mae", "r2", "outside_bounds")}
        for row in results if row["segment"] == "all" and row["model"] == "gam_final"
    }
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False),
                             encoding="utf-8")
    return metadata

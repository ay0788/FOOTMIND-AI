"""Regression checks for the isolated training-only experiment."""

from io import BytesIO

import joblib
import numpy as np
import pandas as pd

from src.ml.performance_optimization import (
    FractionalLogit, REFERENCE, configurations, evaluate, fit_smooth, fractional_convergence,
    geometry_interaction, paired_interval, smooth_configurations, smooth_pipeline, stable_logit,
    training_data, zone_frames,
)
from src.ml.residual_analysis import grouped_folds
from src.ml.train_models import FEATURES


def test_training_data_preserves_historical_partition():
    X, y, groups = training_data()
    assert list(X.columns) == FEATURES
    assert len(X) == len(y) == len(groups) == 1180
    assert groups.nunique() == 293
    for train, validation in grouped_folds(X, y, groups, 5):
        assert set(groups.iloc[train]).isdisjoint(groups.iloc[validation])


def test_configuration_search_includes_reference_and_all_dimensions():
    configs = configurations()
    assert configs[0] == REFERENCE
    assert configs == configurations()
    assert len(configs) == len({tuple(sorted(params.items())) for params in configs})
    assert all(len({params[key] for params in configs}) > 1 for key in REFERENCE)


def test_nested_reference_only_gives_identical_predictions():
    X, y, groups = training_data()
    subset = groups.isin(groups.unique()[:50])
    result = evaluate(X[subset], y[subset], groups[subset],
                      outer_splits=3, inner_splits=2, candidates=[REFERENCE])
    oof = result["oof"]
    np.testing.assert_allclose(oof["prediction"], oof["candidate"])
    assert len(oof) == subset.sum()
    assert oof.groupby("fixture_id")["fold"].nunique().eq(1).all()
    assert result["decision"].iloc[0]["rmse_improvement_pct"] == 0


def test_fixture_bootstrap_keeps_errors_paired():
    predictions = pd.DataFrame({
        "fixture_id": [1, 1, 2, 3],
        "target": [.2, .3, .4, .5],
        "prediction": [.4, .6, .7, .8],
        "candidate": [.2, .3, .4, .5],
    })
    low, high = paired_interval(predictions)
    assert low <= high < 0


def test_logit_endpoints_and_fractional_mean():
    target = np.array([0., .2, .4, 1.])
    transformed = stable_logit(target)
    assert np.isfinite(transformed).all()
    assert np.all(np.diff(transformed) > 0)
    design = np.zeros((len(target), 1))
    model = FractionalLogit().fit(design, target)
    np.testing.assert_allclose(model.predict(design), target.mean(), atol=1e-4)


def test_spline_variants_predict_at_original_scale_with_unseen_category():
    X, y, _ = training_data()
    fit = X.iloc[:60]
    prediction_rows = X.iloc[60:65].copy()
    prediction_rows["last_action"] = "unseen_category"
    for _, options in smooth_configurations().groupby("model"):
        model = fit_smooth(next(options.itertuples(index=False)), fit, y.iloc[:60])
        prediction = model.predict(prediction_rows)
        assert prediction.shape == (5,)
        assert np.isfinite(prediction).all()
        if options["link"].iloc[0] != "identity":
            assert ((prediction > 0) & (prediction < 1)).all()


def test_zones_partition_shots_and_interaction_dimension():
    frame = pd.DataFrame({"distance": [9.9, 10., 18., 18.1], "angle": [20., 30., 40., 50.]})
    zones = dict(zone_frames(frame))
    assert [len(zones[name]) for name in ("<10 m", "10–18 m", ">18 m")] == [1, 2, 1]
    assert geometry_interaction(frame).shape == (4, 1)


def test_final_gam_gradient_and_joblib_round_trip():
    X, y, _ = training_data()
    X, y = X.iloc[:180], y.iloc[:180]
    candidate = smooth_pipeline(knots=3, strength=10, link="fractional", interaction=False).fit(X, y)
    diagnostic = fractional_convergence(candidate, X, y)
    assert diagnostic["iterations"] < diagnostic["max_iterations"]
    assert diagnostic["gradient_inf_norm"] <= diagnostic["solver_tolerance"]
    stream = BytesIO()
    joblib.dump(candidate, stream)
    stream.seek(0)
    restored = joblib.load(stream)
    np.testing.assert_array_equal(candidate.predict(X), restored.predict(X))

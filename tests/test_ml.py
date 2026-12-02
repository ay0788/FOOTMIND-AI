"""Automated tests for FootMind AI."""

import numpy as np
import pytest

from src.data.features import shot_geometry

from src.ml.train_models import (
    ROOT,
    load_data,
    split_data
)

from src.ml.predict import (
    predict_xg,
    load_model
)


def test_dataset():

    df, X, y, groups = load_data(

        ROOT / "data/processed/football_shots.csv"

    )

    assert len(df) == 1500

    assert X.shape[1] == 8

    assert df["shot_id"].is_unique

    assert y.between(0, 1).all()


def test_group_split():

    _, X, y, groups = load_data(

        ROOT / "data/processed/football_shots.csv"

    )

    train_idx, test_idx = split_data(

        X, y, groups

    )

    train_groups = set(

        groups.iloc[train_idx]

    )

    test_groups = set(

        groups.iloc[test_idx]

    )

    assert train_groups.isdisjoint(test_groups)

    assert len(train_idx) + len(test_idx) == len(X)


def test_geometry():

    distance, angle = shot_geometry(0.9, 0.5)

    assert distance == pytest.approx(10.5)

    assert 0 < angle < 180


def test_invalid_geometry():

    with pytest.raises(ValueError):

        shot_geometry(1.5, 0.5)


@pytest.fixture
def valid_shot():

    _, metadata = load_model()

    return {

        "x": 0.9,

        "y": 0.5,

        "minute": 60,

        **{

            column: values[0]

            for column, values in
            metadata["categories"].items()

        }

    }


def test_prediction(valid_shot):

    prediction = predict_xg(valid_shot)

    assert isinstance(prediction, float)

    assert np.isfinite(prediction)

    assert 0 <= prediction <= 1


def test_invalid_coordinates(valid_shot):

    valid_shot["x"] = 2

    with pytest.raises(ValueError):

        predict_xg(valid_shot)


def test_invalid_category(valid_shot):

    valid_shot["shot_type"] = "InvalidType"

    with pytest.raises(ValueError):

        predict_xg(valid_shot)


def test_missing_input(valid_shot):

    del valid_shot["x"]

    with pytest.raises(ValueError):

        predict_xg(valid_shot)


def test_reproducible_prediction(valid_shot):

    prediction_1 = predict_xg(valid_shot)

    prediction_2 = predict_xg(valid_shot)

    assert prediction_1 == pytest.approx(

        prediction_2

    )


@pytest.mark.parametrize("shot", [None, [], "invalid"])
def test_prediction_requires_a_mapping(shot):
    with pytest.raises(ValueError, match="Shot features must be a mapping"):
        predict_xg(shot)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("minute", True),
        ("minute", np.bool_(False)),
        ("x", False),
        ("x", float("nan")),
        ("y", float("inf")),
        ("minute", "-inf"),
        ("minute", 10**1000),
        ("minute", None),
        ("minute", [60]),
        ("minute", "not a number"),
    ],
)
def test_prediction_rejects_invalid_numeric_values(valid_shot, field, value):
    with pytest.raises(ValueError, match=f"{field} must be a finite number"):
        predict_xg({**valid_shot, field: value})


@pytest.mark.parametrize("minute", [-1, 60.5, 131])
def test_prediction_rejects_minutes_outside_the_contract(valid_shot, minute):
    with pytest.raises(ValueError, match="minute must be an integer between 0 and 130"):
        predict_xg({**valid_shot, "minute": minute})


def test_blocked_pass_is_explicitly_rejected(valid_shot):
    _, metadata = load_model()
    assert "BlockedPass" not in metadata["categories"]["last_action"]
    with pytest.raises(ValueError, match="Unsupported category for last_action: 'BlockedPass'"):
        predict_xg({**valid_shot, "last_action": "BlockedPass"})


def test_prediction_preserves_reference_and_missing_action():
    shot = {"x": .9, "y": .5, "minute": 60, "situation": "OpenPlay", "shot_type": "RightFoot"}
    reference = predict_xg(shot)
    assert reference == pytest.approx(0.2887504419019999, abs=1e-12, rel=0)
    assert predict_xg({**shot, "last_action": None}) == reference
    assert predict_xg({**shot, "last_action": "Goal"}) == reference
    assert predict_xg({**shot, "x": "0.9", "minute": np.int64(60)}) == reference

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
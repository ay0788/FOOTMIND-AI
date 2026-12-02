"""FootMind AI — xG inference engine."""

import json

from collections.abc import Mapping
from decimal import Decimal
from functools import lru_cache
from numbers import Real

import numpy as np
import pandas as pd
import joblib

from src.data.features import shot_geometry

from src.ml.train_models import (
    ROOT,
    FEATURES,
    CAT,
    AMBIGUOUS
)


@lru_cache(maxsize=1)
def load_model():

    model_path = ROOT / "models/best_xg_model.pkl"

    metadata_path = ROOT / "models/metrics.json"

    if not model_path.exists():

        raise FileNotFoundError(
            "Model not found. Train the model first."
        )

    model = joblib.load(model_path)

    metadata = json.loads(

        metadata_path.read_text(
            encoding="utf-8"
        )

    )

    return model, metadata


def predict_xg(shot_features: Mapping[str, object]) -> float:
    """
    Estimate Understat-style xG for a new shot.
    """

    if not isinstance(shot_features, Mapping):
        raise ValueError("Shot features must be a mapping")

    required = {

        "x",
        "y",
        "minute",
        "situation",
        "shot_type"

    }

    missing = required.difference(shot_features)

    if missing:

        raise ValueError(
            f"Missing input fields: {', '.join(sorted(missing))}"
        )

    row = {}

    # Validate numerical features

    for column in ["x", "y", "minute"]:

        value = shot_features[column]
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (Real, Decimal, str)):
            raise ValueError(f"{column} must be a finite number")

        try:

            row[column] = float(value)

        except (ValueError, TypeError, OverflowError):

            raise ValueError(f"{column} must be a finite number") from None

        if not np.isfinite(row[column]):

            raise ValueError(f"{column} must be a finite number")

    if not 0 <= row["x"] <= 1:

        raise ValueError("x must be between 0 and 1")

    if not 0 <= row["y"] <= 1:

        raise ValueError("y must be between 0 and 1")

    if not (
        0 <= row["minute"] <= 130
        and row["minute"].is_integer()
    ):

        raise ValueError("minute must be an integer between 0 and 130")

    # Calculate derived features

    row["distance"], row["angle"] = shot_geometry(

        row["x"],

        row["y"]

    )

    model, metadata = load_model()

    # Validate categorical features

    for column in CAT:

        value = shot_features.get(column)

        if column == "last_action":

            if value is None:

                value = "Unknown"

            elif isinstance(value, str) and (
                value in AMBIGUOUS
            ):

                value = "Unknown"

        if not isinstance(value, str):

            raise ValueError(
                f"Invalid category for {column}"
            )

        if value not in metadata["categories"][column]:

            raise ValueError(
                f"Unsupported category for {column}: {value!r}"
            )

        row[column] = value

    # Create model input

    input_df = pd.DataFrame(

        [row],

        columns=FEATURES

    )

    # Predict xG

    prediction = float(

        model.predict(input_df)[0]

    )

    if not np.isfinite(prediction):

        raise ValueError("Invalid model prediction")

    # Keep UI output within xG bounds

    return float(

        np.clip(prediction, 0, 1)

    )

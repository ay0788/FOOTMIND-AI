"""Model evaluation utilities."""

import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


def metrics(y_true, y_pred):
    """Calculate regression evaluation metrics."""

    y_pred = np.asarray(y_pred)

    return {
        "MAE": float(
            mean_absolute_error(y_true, y_pred)
        ),

        "RMSE": float(
            np.sqrt(mean_squared_error(y_true, y_pred))
        ),

        "R2": float(
            r2_score(y_true, y_pred)
        ),

        "Outside_bounds": int(
            ((y_pred < 0) | (y_pred > 1)).sum()
        )
    }


def plots(y_true, y_pred, folder):
    """Generate prediction and residual plots."""

    folder.mkdir(parents=True, exist_ok=True)

    # Actual vs predicted xG

    fig, ax = plt.subplots(figsize=(8, 6))

    ax.scatter(
        y_true,
        y_pred,
        alpha=0.6,
        label="Predictions"
    )

    ax.plot(
        [0, 1],
        [0, 1],
        "--",
        label="Perfect prediction"
    )

    ax.set_xlabel("Understat xG")
    ax.set_ylabel("Predicted xG")
    ax.set_title("Reference vs Predicted xG")
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        folder / "predictions.png",
        dpi=200
    )

    plt.close(fig)

    # Residual distribution

    residuals = np.asarray(y_true) - y_pred

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.hist(
        residuals,
        bins=30,
        edgecolor="black",
        alpha=0.7
    )

    ax.axvline(
        0,
        linestyle="--"
    )

    ax.set_xlabel("Prediction residual")
    ax.set_ylabel("Frequency")
    ax.set_title("Residual Distribution")

    fig.tight_layout()

    fig.savefig(
        folder / "residuals.png",
        dpi=200
    )

    plt.close(fig)
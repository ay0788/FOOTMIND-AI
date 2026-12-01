"""Explainable Machine Learning utilities."""

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.inspection import permutation_importance


def explain(model, X, y, folder):
    """Calculate and visualize feature importance."""

    folder.mkdir(parents=True, exist_ok=True)

    result = permutation_importance(
        model,
        X,
        y,
        scoring="neg_root_mean_squared_error",
        n_repeats=15,
        random_state=42,
        n_jobs=1
    )

    importance = pd.DataFrame({
        "Feature": X.columns,

        "Importance": result.importances_mean,

        "Std": result.importances_std
    })

    importance = importance.sort_values(
        "Importance",
        ascending=False
    )

    importance.to_csv(
        folder / "permutation_importance.csv",
        index=False
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.barh(
        importance["Feature"],
        importance["Importance"],
        xerr=importance["Std"],
        capsize=4
    )

    ax.invert_yaxis()

    ax.set_xlabel(
        "Increase in RMSE after permutation"
    )

    ax.set_title(
        "FootMind AI — Feature Importance"
    )

    fig.tight_layout()

    fig.savefig(
        folder / "permutation_importance.png",
        dpi=200
    )

    plt.close(fig)

    return importance

"""FootMind AI — Complete xG training pipeline."""

from pathlib import Path
import json

import numpy as np
import pandas as pd
import joblib
import sklearn

from sklearn.base import clone

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder
)

from sklearn.model_selection import (
    GroupShuffleSplit,
    GroupKFold,
    GridSearchCV
)

from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression

from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor
)

from src.data.features import shot_geometry
from src.ml.evaluate import metrics, plots
from src.ml.explainability import explain


# 1. PROJECT CONFIGURATION


ROOT = Path(__file__).resolve().parents[2]

RANDOM_STATE = 42

NUM = [
    "x",
    "y",
    "distance",
    "angle",
    "minute"
]

CAT = [
    "situation",
    "shot_type",
    "last_action"
]

FEATURES = NUM + CAT

TARGET = "understat_xg"

GROUP = "fixture_id"

# Conservative policy pending source verification

AMBIGUOUS = {
    "Goal",
    "Save",
    "FormationChange",
    "OffsideProvoked",
    "CornerAwarded"
}



# 2. DATA LOADING AND VALIDATION

def load_data(path):

    df = pd.read_csv(path)

    required = FEATURES + [
        TARGET,
        GROUP,
        "shot_id"
    ]

    missing = set(required) - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    assert df["shot_id"].is_unique

    assert df[GROUP].notna().all()

    assert df[TARGET].between(0, 1).all()

    assert df["x"].between(0, 1).all()

    assert df["y"].between(0, 1).all()

    assert np.isfinite(
        df[NUM].to_numpy()
    ).all()

    # Verify consistency with M1's geometry

    geometry = np.array([
        shot_geometry(x, y)
        for x, y in zip(df["x"], df["y"])
    ])

    np.testing.assert_allclose(
        geometry,
        df[["distance", "angle"]].to_numpy(),
        atol=1e-5,
        rtol=1e-5
    )

    X = df[FEATURES].copy()

    for column in CAT:

        X[column] = (
            X[column]
            .astype(object)
            .where(X[column].notna(), np.nan)
        )

    X["last_action"] = X["last_action"].replace(
        list(AMBIGUOUS),
        "Unknown"
    )

    y = df[TARGET].copy()

    groups = df[GROUP].copy()

    print("Dataset loaded:", df.shape)

    print("Predictive features:", X.shape[1])

    print("Unique matches:", groups.nunique())

    print("Data validation: PASSED")

    return df, X, y, groups


# 3. GROUP-BASED TRAIN/TEST SPLIT

def split_data(X, y, groups):

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=RANDOM_STATE
    )

    train_idx, test_idx = next(
        splitter.split(X, y, groups)
    )

    train_groups = set(
        groups.iloc[train_idx]
    )

    test_groups = set(
        groups.iloc[test_idx]
    )

    assert train_groups.isdisjoint(test_groups)

    assert len(train_idx) + len(test_idx) == len(X)

    print("Train shots:", len(train_idx))

    print("Test shots:", len(test_idx))

    print("Train matches:", len(train_groups))

    print("Test matches:", len(test_groups))

    print("Group leakage check: PASSED")

    return train_idx, test_idx


# 4. PREPROCESSING PIPELINE

def preprocessing():

    numeric_pipeline = Pipeline([

        (
            "imputer",
            SimpleImputer(strategy="median")
        ),

        (
            "scaler",
            StandardScaler()
        )

    ])

    categorical_pipeline = Pipeline([

        (
            "imputer",
            SimpleImputer(
                strategy="constant",
                fill_value="Unknown"
            )
        ),

        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            )
        )

    ])

    return ColumnTransformer([

        (
            "numeric",
            numeric_pipeline,
            NUM
        ),

        (
            "categorical",
            categorical_pipeline,
            CAT
        )

    ])


# 5. MODEL CONFIGURATION

def get_models():

    return {

        "Dummy Regressor": (

            DummyRegressor(strategy="mean"),

            {}

        ),

        "Linear Regression": (

            LinearRegression(),

            {}

        ),

        "Random Forest": (

            RandomForestRegressor(
                random_state=RANDOM_STATE,
                n_jobs=2
            ),

            {
                "model__n_estimators": [100, 200],

                "model__max_depth": [None, 8],

                "model__min_samples_leaf": [1, 3]
            }

        ),

        "Gradient Boosting": (

            GradientBoostingRegressor(
                random_state=RANDOM_STATE
            ),

            {
                "model__n_estimators": [100, 200],

                "model__learning_rate": [0.05, 0.1],

                "model__max_depth": [2, 3]
            }

        )

    }


# 6. COMPLETE TRAINING FUNCTION

def train(root=ROOT):

    root = Path(root)

    report_dir = root / "reports/ml_evaluation"

    model_dir = root / "models"

    report_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    model_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 60)

    print("FOOTMIND AI — PREDICTIVE INTELLIGENCE")

    print("=" * 60)

    # Load dataset

    df, X, y, groups = load_data(
        root / "data/processed/football_shots.csv"
    )

    # Split dataset

    train_idx, test_idx = split_data(
        X, y, groups
    )

    X_train = X.iloc[train_idx].copy()

    X_test = X.iloc[test_idx].copy()

    y_train = y.iloc[train_idx].copy()

    y_test = y.iloc[test_idx].copy()

    groups_train = groups.iloc[train_idx]

    groups_test = groups.iloc[test_idx]

    split_report = pd.DataFrame({

        "Dataset": ["Train", "Test"],

        "Shots": [
            len(X_train),
            len(X_test)
        ],

        "Matches": [
            groups_train.nunique(),
            groups_test.nunique()
        ]

    })

    split_report.to_csv(
        report_dir / "train_test_split.csv",
        index=False
    )

    df[FEATURES].isna().sum().to_csv(
        report_dir / "missing_values.csv",
        header=["Missing"]
    )

    # Cross-validation

    cv = GroupKFold(n_splits=5)

    scoring = {

        "MAE": "neg_mean_absolute_error",

        "RMSE": "neg_root_mean_squared_error",

        "R2": "r2"

    }

    models = get_models()

    fitted_models = {}

    cv_results = []

    # Train and optimize each model

    for name, (model, parameters) in models.items():

        print("\nTraining:", name, flush=True)

        pipeline = Pipeline([

            (
                "preprocessor",
                preprocessing()
            ),

            (
                "model",
                model
            )

        ])

        search = GridSearchCV(

            estimator=pipeline,

            param_grid=parameters,

            scoring=scoring,

            refit="RMSE",

            cv=cv,

            n_jobs=1,

            error_score="raise"

        )

        search.fit(
            X_train,
            y_train,
            groups=groups_train
        )

        fitted_models[name] = (
            search.best_estimator_
        )

        i = search.best_index_

        results = search.cv_results_

        cv_results.append({

            "Model": name,

            "CV_MAE": float(
                -results["mean_test_MAE"][i]
            ),

            "CV_RMSE": float(
                -results["mean_test_RMSE"][i]
            ),

            "CV_RMSE_STD": float(
                results["std_test_RMSE"][i]
            ),

            "CV_R2": float(
                results["mean_test_R2"][i]
            ),

            "Parameters": json.dumps(
                search.best_params_
            )

        })

        print(
            "Best parameters:",
            search.best_params_
        )

        print(
            "CV RMSE:",
            round(-search.best_score_, 5)
        )

    # 7. MODEL SELECTION

    cv_comparison = pd.DataFrame(
        cv_results
    ).sort_values(
        "CV_RMSE"
    ).reset_index(drop=True)

    cv_comparison.to_csv(

        report_dir / "cv_model_comparison.csv",

        index=False

    )

    candidates = cv_comparison[
        cv_comparison["Model"] != "Dummy Regressor"
    ]

    best_model_name = candidates.iloc[0]["Model"]

    best_pipeline = fitted_models[best_model_name]

    best_cv_rmse = float(
        candidates.iloc[0]["CV_RMSE"]
    )

    baseline_rmse = float(

        cv_comparison.loc[

            cv_comparison["Model"] == "Dummy Regressor",

            "CV_RMSE"

        ].iloc[0]

    )

    beats_baseline = best_cv_rmse < baseline_rmse

    print("\nCROSS-VALIDATION RESULTS")

    print(cv_comparison.to_string(index=False))

    print("\nSelected model:", best_model_name)

    print("Beats baseline:", beats_baseline)

    if not beats_baseline:

        print(
            "WARNING: Selected model does not "
            "outperform the baseline."
        )

    # 8. EXPLAINABLE AI

    print("\nCalculating feature importance...")

    explanation_split = GroupShuffleSplit(

        n_splits=1,

        test_size=0.20,

        random_state=43

    )

    a, b = next(

        explanation_split.split(

            X_train,

            y_train,

            groups_train

        )

    )

    assert set(
        groups_train.iloc[a]
    ).isdisjoint(
        groups_train.iloc[b]
    )

    explanation_model = clone(best_pipeline)

    explanation_model.fit(

        X_train.iloc[a],

        y_train.iloc[a]

    )

    importance = explain(

        explanation_model,

        X_train.iloc[b],

        y_train.iloc[b],

        report_dir

    )

    print(importance.to_string(index=False))

    # 9. FINAL TEST EVALUATION

    test_results = []

    for name, model in fitted_models.items():

        predictions = model.predict(X_test)

        assert np.isfinite(predictions).all()

        model_metrics = metrics(

            y_test,

            predictions

        )

        test_results.append({

            "Model": name,

            **model_metrics

        })

    comparison = pd.DataFrame(

        test_results

    ).sort_values("RMSE").reset_index(drop=True)

    comparison.to_csv(

        root / "reports/model_comparison.csv",

        index=False

    )

    print("\nFINAL TEST RESULTS")

    print(comparison.to_string(index=False))

    best_predictions = best_pipeline.predict(

        X_test

    )

    plots(

        y_test,

        best_predictions,

        report_dir

    )

    # 10. MODEL SERIALIZATION

    model_path = model_dir / "best_xg_model.pkl"

    joblib.dump(

        best_pipeline,

        model_path

    )

    # Verify saved model

    loaded_pipeline = joblib.load(model_path)

    loaded_predictions = loaded_pipeline.predict(

        X_test

    )

    np.testing.assert_allclose(

        best_predictions,

        loaded_predictions

    )

    print("\nModel serialization: PASSED")

    # ======================================
    # 11. MODEL METADATA
    # ======================================

    encoder = (

        best_pipeline

        .named_steps["preprocessor"]

        .named_transformers_["categorical"]

        .named_steps["encoder"]

    )

    metadata = {

        "best_model": best_model_name,

        "target": TARGET,

        "features": FEATURES,

        "categories": {

            column: list(map(str, values))

            for column, values in zip(

                CAT,

                encoder.categories_

            )

        },

        "sklearn_version": sklearn.__version__,

        "random_state": RANDOM_STATE,

        "train_shots": len(X_train),

        "test_shots": len(X_test),

        "train_matches": int(
            groups_train.nunique()
        ),

        "test_matches": int(
            groups_test.nunique()
        ),

        "minute_min": int(
            X_train["minute"].min()
        ),

        "minute_max": int(
            X_train["minute"].max()
        ),

        "best_cv_rmse": best_cv_rmse,

        "baseline_cv_rmse": baseline_rmse,

        "beats_baseline_cv": beats_baseline,

        "test_metrics": metrics(

            y_test,

            best_predictions

        )

    }

    with open(

        model_dir / "metrics.json",

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(

            metadata,

            file,

            indent=4

        )

    # 12. EVALUATION REPORT

    report = f"""# FootMind AI — ML Evaluation

## Selected model

{best_model_name}

## Dataset

- Training shots: {len(X_train)}
- Testing shots: {len(X_test)}
- Training matches: {groups_train.nunique()}
- Testing matches: {groups_test.nunique()}
- Shared matches: 0

## Cross-validation

- Best CV RMSE: {best_cv_rmse:.6f}
- Baseline CV RMSE: {baseline_rmse:.6f}
- Beats baseline: {beats_baseline}

## Final test metrics

{metadata["test_metrics"]}

## Limitations

- The model approximates Understat xG.
- It is not a calibrated goal probability model.
- The dataset covers one season only.
- Rare shot categories may be less reliable.
- Ambiguous last actions are mapped to Unknown.
- Permutation importance is not causal.
- Raw predictions are used for evaluation.
- UI predictions are clipped to [0, 1].
"""

    (root / "reports/ml_evaluation.md").write_text(

        report,

        encoding="utf-8"

    )

    print("\n" + "=" * 60)

    print("TRAINING COMPLETED")

    print("Selected model:", best_model_name)

    print("Model saved:", model_path)

    print("=" * 60)

    return cv_comparison, comparison



if __name__ == "__main__":

    train()

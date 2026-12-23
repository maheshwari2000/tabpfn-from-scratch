
"""Memory-conscious PaySim model training and comparison."""
from __future__ import annotations

import os
os.environ.setdefault("TABPFN_MPS_MEMORY_FRACTION", "0.7")

import argparse
import gc
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils import resample

from .data import load_paysim, chronological_split
from .features import build_features, FEATURE_COLUMNS
from .evaluation import (
    choose_threshold,
    classification_metrics,
    population_stability_index,
)


def bounded_balanced_sample(frame, max_rows, seed=42):
    """Create a bounded class-balanced training sample."""
    if len(frame) <= max_rows:
        return frame.copy().sort_values("step").reset_index(drop=True)

    positives = frame[frame["isFraud"] == 1]
    negatives = frame[frame["isFraud"] == 0]

    positive_n = min(len(positives), max(1, max_rows // 2))
    negative_n = min(len(negatives), max_rows - positive_n)

    pos = resample(
        positives, replace=False,
        n_samples=positive_n, random_state=seed
    )
    neg = resample(
        negatives, replace=False,
        n_samples=negative_n, random_state=seed
    )

    return (
        pd.concat([pos, neg])
        .sort_values("step")
        .reset_index(drop=True)
    )


def make_preprocessor():
    numeric = [
        "step", "amount", "oldbalanceOrg", "oldbalanceDest",
        "hour_of_day", "day_index",
        "amount_to_origin_balance",
        "origin_balance_is_zero",
        "destination_balance_is_zero",
    ]

    categorical = ["type"]

    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scale", StandardScaler()),
                ]),
                numeric,
            ),
            (
                "cat",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False
                ),
                categorical,
            ),
        ],
        remainder="drop",
    )


def make_models():
    return {
        "logistic_regression": Pipeline([
            ("preprocess", make_preprocessor()),
            ("model", LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                solver="liblinear",
                random_state=42,
            )),
        ]),

        "hist_gradient_boosting": Pipeline([
            ("preprocess", make_preprocessor()),
            ("model", HistGradientBoostingClassifier(
                max_iter=150,
                learning_rate=0.08,
                max_leaf_nodes=15,
                l2_regularization=1.0,
                random_state=42,
            )),
        ]),
    }


def tabpfn_predict_in_batches(model, X, batch_size=25):
    """Run TabPFN inference in small batches."""
    predictions = []

    for start in range(0, len(X), batch_size):
        end = min(start + batch_size, len(X))

        batch = X.iloc[start:end]

        probabilities = model.predict_proba(batch)[:, 1]
        predictions.append(probabilities)

        print(
            f"  TabPFN predicted {end:,}/{len(X):,} rows"
        )

        gc.collect()

    return np.concatenate(predictions)


def evaluate_model(
    name,
    model,
    X_train,
    y_train,
    X_val,
    y_val,
    X_test,
    y_test,
    test_steps,
    metrics_dir,
):
    print(f"\nTraining/preparing {name} ...")

    model.fit(X_train, y_train)

    if name == "tabpfn":
        val_prob = tabpfn_predict_in_batches(
            model, X_val, batch_size=25
        )
        test_prob = tabpfn_predict_in_batches(
            model, X_test, batch_size=25
        )
    else:
        val_prob = model.predict_proba(X_val)[:, 1]
        test_prob = model.predict_proba(X_test)[:, 1]

    threshold = float(choose_threshold(y_val, val_prob))

    metrics = classification_metrics(
        y_test, test_prob, threshold
    )

    metrics["model"] = name
    metrics["threshold"] = threshold
    metrics["evaluation_rows"] = len(y_test)

    predictions = pd.DataFrame({
        "step": test_steps.to_numpy(),
        "y_true": y_test.to_numpy(),
        "probability": test_prob,
        "prediction": (test_prob >= threshold).astype(int),
    })

    predictions.to_csv(
        metrics_dir / f"predictions_{name}.csv",
        index=False,
    )

    print(json.dumps(metrics, indent=2))

    fitted = {
        "estimator": model,
        "threshold": threshold,
        "features": FEATURE_COLUMNS,
    }

    return metrics, fitted


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--data", required=True)
    parser.add_argument("--output", default="artifacts")
    parser.add_argument("--metrics", default="metrics")

    parser.add_argument(
        "--max-train-rows",
        type=int,
        default=1000,
    )

    parser.add_argument(
        "--validation-rows",
        type=int,
        default=500,
    )

    parser.add_argument(
        "--test-rows",
        type=int,
        default=1000,
    )

    parser.add_argument(
        "--skip-tabpfn",
        action="store_true",
    )

    args = parser.parse_args()

    if min(
        args.max_train_rows,
        args.validation_rows,
        args.test_rows,
    ) < 1:
        parser.error("All row limits must be positive.")

    artifact_dir = Path(args.output)
    metrics_dir = Path(args.metrics)

    artifact_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    print("Loading PaySim dataset...")

    df = load_paysim(args.data)

    train_df, val_df, test_df = chronological_split(df)

    # Keep the latest chronological validation and test windows.
    val_df = val_df.tail(args.validation_rows).copy()
    test_df = test_df.tail(args.test_rows).copy()

    train_sample = bounded_balanced_sample(
        train_df, args.max_train_rows
    )

    print(
        f"Training rows: {len(train_sample):,}\n"
        f"Validation rows: {len(val_df):,}\n"
        f"Test rows: {len(test_df):,}"
    )

    print(
        "Training uses a balanced sample. "
        "Validation and test retain natural class prevalence."
    )

    X_train = build_features(train_sample)
    y_train = train_sample["isFraud"].astype(int)

    X_val = build_features(val_df)
    y_val = val_df["isFraud"].astype(int)

    X_test = build_features(test_df)
    y_test = test_df["isFraud"].astype(int)

    test_steps = test_df["step"].reset_index(drop=True)

    models = make_models()

    if not args.skip_tabpfn:
        try:
            from tabpfn import TabPFNClassifier

            models["tabpfn"] = TabPFNClassifier(
                n_estimators=1,
                device="mps",
                fit_mode="low_memory",
                memory_saving_mode=True,
                random_state=42,
            )

        except Exception as exc:
            warnings.warn(
                f"Could not initialize TabPFN: {exc}"
            )

    result_rows = []
    fitted_models = {}

    for name, model in models.items():

        try:
            metrics, fitted = evaluate_model(
                name=name,
                model=model,
                X_train=X_train,
                y_train=y_train,
                X_val=X_val,
                y_val=y_val,
                X_test=X_test,
                y_test=y_test,
                test_steps=test_steps,
                metrics_dir=metrics_dir,
            )

            result_rows.append(metrics)
            fitted_models[name] = fitted

        except Exception as exc:
            warnings.warn(
                f"{name} failed and will be skipped: {exc}"
            )

            if name == "tabpfn":
                try:
                    import torch
                    if torch.backends.mps.is_available():
                        torch.mps.empty_cache()
                except Exception:
                    pass

            gc.collect()

    if not result_rows:
        raise RuntimeError("No models completed successfully.")

    results = (
        pd.DataFrame(result_rows)
        .sort_values(
            "average_precision",
            ascending=False
        )
        .reset_index(drop=True)
    )

    results.to_csv(
        metrics_dir / "model_comparison.csv",
        index=False,
    )

    best_name = str(results.iloc[0]["model"])

    joblib.dump(
        fitted_models[best_name],
        artifact_dir / "model.joblib",
    )

    # Calculate drift using bounded samples to control memory.
    train_drift_features = build_features(train_sample)

    drift_columns = [
        "amount",
        "oldbalanceOrg",
        "oldbalanceDest",
        "amount_to_origin_balance",
    ]

    drift_rows = []

    for col in drift_columns:
        drift_rows.append({
            "feature": col,
            "psi": population_stability_index(
                train_drift_features[col],
                X_test[col],
            ),
        })

    pd.DataFrame(drift_rows).to_csv(
        metrics_dir / "drift_report.csv",
        index=False,
    )

    metadata = {
        "selected_model": best_name,
        "threshold": fitted_models[best_name]["threshold"],
        "features": list(FEATURE_COLUMNS),
        "train_rows_full": int(len(train_df)),
        "train_rows_used": int(len(train_sample)),
        "validation_rows_used": int(len(val_df)),
        "test_rows_used": int(len(test_df)),
        "train_step_max": float(train_df["step"].max()),
        "validation_step_min": float(val_df["step"].min()),
        "validation_step_max": float(val_df["step"].max()),
        "test_step_min": float(test_df["step"].min()),
        "test_step_max": float(test_df["step"].max()),
        "evaluation_note": (
            "All models use the same chronological validation "
            "and test windows. Training sample is class-balanced; "
            "validation and test retain natural prevalence. "
            "PaySim is synthetic."
        ),
    }

    (artifact_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2)
    )

    print(f"\nSelected model: {best_name}")
    print(f"Artifacts: {artifact_dir.resolve()}")
    print(f"Metrics: {metrics_dir.resolve()}")

    print("\nModel comparison:")
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()

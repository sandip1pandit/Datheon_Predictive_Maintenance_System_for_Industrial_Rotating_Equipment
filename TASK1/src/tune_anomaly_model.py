
from pathlib import Path
from itertools import product

import joblib
import pandas as pd

from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    f1_score,
)

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "processed" / "processed_dataset.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_DIR = BASE_DIR / "models"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)


def find_best_threshold(y_true, scores):

    precision, recall, thresholds = precision_recall_curve(
        y_true,
        scores,
    )

    f1_scores = (
        2 * precision[:-1] * recall[:-1]
        / (precision[:-1] + recall[:-1] + 1e-10)
    )

    best_index = f1_scores.argmax()

    return (
        thresholds[best_index],
        precision[best_index],
        recall[best_index],
        f1_scores[best_index],
    )


def main():

    df = pd.read_csv(DATA_PATH)

    features = [
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]",
        "Temperature difference [K]",
        "Mechanical power [W]",
    ]

    X = df[features]
    y = df["Machine failure"]

    # 60% training, 20% validation, 20% testing
    X_dev, X_test, y_dev, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_dev,
        y_dev,
        test_size=0.25,
        random_state=42,
        stratify=y_dev,
    )

    X_train_normal = X_train[y_train == 0]

    print("Training records:", len(X_train))
    print("Normal training records:", len(X_train_normal))
    print("Validation records:", len(X_val))
    print("Testing records:", len(X_test))

    # Hyperparameter combinations
    configurations = list(product(
        [200, 400],
        ["auto", 0.8],
        [0.8, 1.0],
    ))

    tuning_results = []
    best_model = None
    best_threshold = None
    best_f1 = -1
    best_params = None

    print("\nSTARTING HYPERPARAMETER TUNING")

    for n_estimators, max_samples, max_features in configurations:

        params = {
            "n_estimators": n_estimators,
            "max_samples": max_samples,
            "max_features": max_features,
            "random_state": 42,
        }

        model = IsolationForest(**params)

        model.fit(X_train_normal)

        # Higher score means more anomalous
        val_scores = -model.score_samples(X_val)

        threshold, precision, recall, f1 = find_best_threshold(
            y_val,
            val_scores,
        )

        tuning_results.append({
            **params,
            "threshold": threshold,
            "validation_precision": precision,
            "validation_recall": recall,
            "validation_f1": f1,
        })

        print(
            f"Trees={n_estimators}, "
            f"Samples={max_samples}, "
            f"Features={max_features}, "
            f"Validation F1={f1:.4f}"
        )

        if f1 > best_f1:
            best_f1 = f1
            best_model = model
            best_threshold = threshold
            best_params = params

    # Save tuning comparison
    tuning_df = pd.DataFrame(tuning_results)

    tuning_df = tuning_df.sort_values(
        "validation_f1",
        ascending=False,
    )

    tuning_df.to_csv(
        OUTPUT_DIR / "anomaly_tuning_results.csv",
        index=False,
    )

    print("\nBEST CONFIGURATION")
    print(best_params)
    print("Best validation F1:", round(best_f1, 4))
    print("Selected threshold:", best_threshold)

    # Evaluate selected model on untouched test set
    test_scores = -best_model.score_samples(X_test)

    test_predictions = (
        test_scores >= best_threshold
    ).astype(int)

    print("\nFINAL TEST CONFUSION MATRIX")
    print(confusion_matrix(y_test, test_predictions))

    print("\nFINAL TEST CLASSIFICATION REPORT")
    print(
        classification_report(
            y_test,
            test_predictions,
            zero_division=0,
        )
    )

    print(
        "Final test F1:",
        round(f1_score(y_test, test_predictions), 4),
    )

    # Save test predictions
    results = X_test.copy()
    results["Actual failure"] = y_test
    results["Anomaly score"] = test_scores
    results["Anomaly prediction"] = test_predictions

    results.to_csv(
        OUTPUT_DIR / "anomaly_test_predictions.csv",
        index=False,
    )

    # Save model, threshold and feature information
    model_bundle = {
        "model": best_model,
        "threshold": best_threshold,
        "features": features,
        "parameters": best_params,
    }

    model_path = MODEL_DIR / "isolation_forest.joblib"

    joblib.dump(model_bundle, model_path)

    print("\nTuning results saved successfully!")
    print("Model saved to:", model_path)


if __name__ == "__main__":
    main()

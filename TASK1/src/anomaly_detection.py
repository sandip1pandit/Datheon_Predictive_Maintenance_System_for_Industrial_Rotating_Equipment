
from pathlib import Path

import joblib
import pandas as pd

from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_curve,
)

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "processed" / "processed_dataset.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_DIR = BASE_DIR / "models"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)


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

    # First split: 80% development, 20% final testing
    X_dev, X_test, y_dev, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    # Second split: 60% training, 20% validation
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev,
        y_dev,
        test_size=0.25,
        random_state=42,
        stratify=y_dev,
    )

    print("Training records:", len(X_train))
    print("Validation records:", len(X_val))
    print("Testing records:", len(X_test))

    # Fit only on normal training observations
    X_train_normal = X_train[y_train == 0]

    model = IsolationForest(
        n_estimators=200,
        contamination="auto",
        random_state=42,
    )

    model.fit(X_train_normal)

    # Higher score means more anomalous
    validation_scores = -model.score_samples(X_val)

    # Find precision-recall trade-off on validation data
    precision, recall, thresholds = precision_recall_curve(
        y_val,
        validation_scores,
    )

    # Calculate F1 for each available threshold
    f1_scores = (
        2 * precision[:-1] * recall[:-1]
        / (precision[:-1] + recall[:-1] + 1e-10)
    )

    best_index = f1_scores.argmax()
    best_threshold = thresholds[best_index]

    print("\nVALIDATION THRESHOLD")
    print("Selected threshold:", best_threshold)
    print("Validation precision:", precision[best_index])
    print("Validation recall:", recall[best_index])
    print("Validation F1:", f1_scores[best_index])

    # Evaluate once on unseen test data
    test_scores = -model.score_samples(X_test)

    test_predictions = (
        test_scores >= best_threshold
    ).astype(int)

    print("\nTEST CONFUSION MATRIX")
    print(confusion_matrix(y_test, test_predictions))

    print("\nTEST CLASSIFICATION REPORT")
    print(
        classification_report(
            y_test,
            test_predictions,
            zero_division=0,
        )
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

    # Save model and its calibrated threshold together
    model_bundle = {
        "model": model,
        "threshold": best_threshold,
        "features": features,
    }

    model_path = MODEL_DIR / "isolation_forest.joblib"
    joblib.dump(model_bundle, model_path)

    print("\nModel and threshold saved to:", model_path)
    print("Threshold calibration completed!")


if __name__ == "__main__":
    main()


from pathlib import Path

import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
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


def find_best_threshold(y_true, probabilities):

    precision, recall, thresholds = precision_recall_curve(
        y_true,
        probabilities,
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

    print("Training records:", len(X_train))
    print("Validation records:", len(X_val))
    print("Testing records:", len(X_test))

    # Train supervised Random Forest
    model = RandomForestClassifier(
        n_estimators=400,
        class_weight="balanced_subsample",
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )

    model.fit(X_train, y_train)

    # Select threshold using validation data
    val_probabilities = model.predict_proba(X_val)[:, 1]

    threshold, precision, recall, f1 = find_best_threshold(
        y_val,
        val_probabilities,
    )

    print("\nVALIDATION RESULTS")
    print("Selected threshold:", threshold)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1-score:", f1)

    # Final independent test evaluation
    test_probabilities = model.predict_proba(X_test)[:, 1]

    test_predictions = (
        test_probabilities >= threshold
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

    print(
        "Test F1-score:",
        round(f1_score(y_test, test_predictions), 4),
    )

    # Save test predictions
    results = X_test.copy()
    results["Actual failure"] = y_test
    results["Failure probability"] = test_probabilities
    results["Predicted failure"] = test_predictions

    results.to_csv(
        OUTPUT_DIR / "random_forest_test_predictions.csv",
        index=False,
    )

    # Save model and threshold
    model_bundle = {
        "model": model,
        "threshold": threshold,
        "features": features,
    }

    model_path = MODEL_DIR / "random_forest.joblib"
    joblib.dump(model_bundle, model_path)

    print("\nModel saved to:", model_path)
    print("Random Forest experiment completed!")


if __name__ == "__main__":
    main()

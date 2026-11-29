
from pathlib import Path

import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "random_forest.joblib"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def main():

    # Load saved model bundle
    bundle = joblib.load(MODEL_PATH)

    model = bundle["model"]
    features = bundle["features"]

    # Extract feature importance
    importance = pd.DataFrame({
        "Feature": features,
        "Importance": model.feature_importances_,
    })

    importance = importance.sort_values(
        by="Importance",
        ascending=False,
    )

    print("\nRANDOM FOREST FEATURE IMPORTANCE")
    print(importance.to_string(index=False))

    # Save importance values
    importance.to_csv(
        OUTPUT_DIR / "feature_importance.csv",
        index=False,
    )

    # Plot feature importance
    plt.figure(figsize=(10, 6))

    sns.barplot(
        data=importance,
        x="Importance",
        y="Feature",
    )

    plt.title("Random Forest Feature Importance")
    plt.xlabel("Importance")
    plt.ylabel("Sensor Features")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "feature_importance.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    print("\nFeature importance report saved!")
    print("CSV:", OUTPUT_DIR / "feature_importance.csv")
    print("Plot:", OUTPUT_DIR / "feature_importance.png")


if __name__ == "__main__":
    main()

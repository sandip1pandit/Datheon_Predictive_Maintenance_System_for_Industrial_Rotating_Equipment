
from pathlib import Path

import joblib


# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent.parent

# Trained Random Forest model
MODEL_PATH = BASE_DIR / "models" / "random_forest.joblib"


def load_model():
    """
    Load the trained Random Forest model bundle.
    """

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    bundle = joblib.load(MODEL_PATH)

    model = bundle["model"]
    threshold = bundle["threshold"]
    features = bundle["features"]

    print("Random Forest model loaded successfully!")
    print(f"Prediction threshold: {threshold}")
    print(f"Expected features: {features}")

    return model, threshold, features

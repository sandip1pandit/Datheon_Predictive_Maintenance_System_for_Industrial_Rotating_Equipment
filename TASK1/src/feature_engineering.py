
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "raw" / "ai4i2020.csv"
OUTPUT_DIR = BASE_DIR / "data" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def main():

    # Load original dataset
    df = pd.read_csv(DATA_PATH)

    # Select useful sensor features
    feature_columns = [
        "Type",
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]",
    ]

    # Keep target separately
    target_column = "Machine failure"

    X = df[feature_columns].copy()
    y = df[target_column].copy()
    
    # Feature 1: Temperature difference
    X["Temperature difference [K]"] = (
        X["Process temperature [K]"]
        - X["Air temperature [K]"]
    )

    # Feature 2: Mechanical power
    import numpy as np

    X["Mechanical power [W]"] = (
        X["Torque [Nm]"]
        * 2 * np.pi
        * X["Rotational speed [rpm]"]
        / 60
    )

    # Convert categorical machine type into numeric columns
    X = pd.get_dummies(
        X,
        columns=["Type"],
        dtype=int
    )

    # Combine features and target
    processed_df = X.copy()
    processed_df[target_column] = y

    # Save processed dataset
    output_path = OUTPUT_DIR / "processed_dataset.csv"

    processed_df.to_csv(output_path, index=False)

    print("FEATURE ENGINEERING PREPARATION COMPLETED!")
    print("\nDataset shape:", processed_df.shape)

    print("\nFeature columns:")
    print(X.columns.tolist())

    print("\nTarget distribution:")
    print(y.value_counts())

    print("\nSaved to:", output_path)


if __name__ == "__main__":
    main()

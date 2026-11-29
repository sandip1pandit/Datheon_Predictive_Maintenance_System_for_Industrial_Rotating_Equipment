
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "raw" / "ai4i2020.csv"
OUTPUT_DIR = BASE_DIR / "outputs"

sns.set_theme(style="whitegrid")


def main():
    df = pd.read_csv(DATA_PATH)

    sensor_columns = [
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]",
    ]

    # Compare average sensor readings by failure status
    comparison = df.groupby("Machine failure")[sensor_columns].mean().T

    comparison.columns = ["Normal", "Failure"]

    print("\nAVERAGE SENSOR VALUES BY FAILURE STATUS")
    print(comparison)

    comparison.to_csv(
        OUTPUT_DIR / "failure_sensor_comparison.csv"
    )

    # Visual comparison
    for column in sensor_columns:

        plt.figure(figsize=(8, 5))

        sns.boxplot(
            data=df,
            x="Machine failure",
            y=column
        )

        plt.title(f"{column} vs Machine Failure")
        plt.xlabel("Machine Failure (0 = Normal, 1 = Failure)")

        plt.savefig(
            OUTPUT_DIR / f"failure_{column.replace(' ', '_')}.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()

    print("\nFAILURE ANALYSIS COMPLETED!")


if __name__ == "__main__":
    main()

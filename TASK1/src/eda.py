
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "raw" / "ai4i2020.csv"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")


def load_data():
    return pd.read_csv(DATA_PATH)


def numerical_analysis(df):
    numerical_columns = df.select_dtypes(include="number").columns

    summary = df[numerical_columns].describe().T

    summary.to_csv(OUTPUT_DIR / "numerical_summary.csv")

    print("\nNUMERICAL SUMMARY")
    print(summary)


def failure_distribution(df):
    plt.figure(figsize=(8, 5))

    sns.countplot(data=df, x="Machine failure")

    plt.title("Machine Failure Distribution")
    plt.xlabel("Machine Failure (0 = No, 1 = Yes)")
    plt.ylabel("Number of Records")

    plt.savefig(
        OUTPUT_DIR / "failure_distribution.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


def sensor_distributions(df):
    sensor_columns = [
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]"
    ]

    for column in sensor_columns:

        plt.figure(figsize=(8, 5))

        sns.histplot(data=df, x=column, kde=True)

        plt.title(f"Distribution of {column}")

        plt.savefig(
            OUTPUT_DIR / f"{column.replace(' ', '_')}.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()


def correlation_analysis(df):
    numerical_df = df.select_dtypes(include="number")

    plt.figure(figsize=(12, 9))

    sns.heatmap(
        numerical_df.corr(),
        annot=True,
        cmap="coolwarm",
        fmt=".2f"
    )

    plt.title("Feature Correlation Heatmap")

    plt.savefig(
        OUTPUT_DIR / "correlation_heatmap.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


def main():
    df = load_data()

    numerical_analysis(df)
    failure_distribution(df)
    sensor_distributions(df)
    correlation_analysis(df)

    print("\nEDA COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    main()


from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "processed" / "processed_dataset.csv"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def main():

    df = pd.read_csv(DATA_PATH)

    # Select continuous sensor features only
    sensor_columns = [
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]",
        "Temperature difference [K]",
        "Mechanical power [W]",
    ]

    results = []

    for column in sensor_columns:

        Q1 = df[column].quantile(0.25)
        Q3 = df[column].quantile(0.75)

        IQR = Q3 - Q1

        lower_limit = Q1 - 1.5 * IQR
        upper_limit = Q3 + 1.5 * IQR

        outliers = df[
            (df[column] < lower_limit)
            | (df[column] > upper_limit)
        ]

        results.append({
            "Feature": column,
            "Q1": Q1,
            "Q3": Q3,
            "IQR": IQR,
            "Lower Limit": lower_limit,
            "Upper Limit": upper_limit,
            "Outlier Count": len(outliers),
            "Outlier Percentage": (
                len(outliers) / len(df)
            ) * 100,
        })

    report = pd.DataFrame(results)

    output_path = OUTPUT_DIR / "outlier_report.csv"

    report.to_csv(output_path, index=False)

    print("\nOUTLIER ANALYSIS RESULTS")
    print(report.to_string(index=False))

    print("\nReport saved to:", output_path)


if __name__ == "__main__":
    main()

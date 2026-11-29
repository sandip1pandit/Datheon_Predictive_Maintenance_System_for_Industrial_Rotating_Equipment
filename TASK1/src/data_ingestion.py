
from pathlib import Path
import pandas as pd

# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_FILE = BASE_DIR / "data" / "raw" / "ai4i2020.csv"
REPORT_DIR = BASE_DIR / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)


def load_dataset(file_path: Path) -> pd.DataFrame:
    """Load the raw AI4I dataset."""

    if not file_path.exists():
        raise FileNotFoundError(f"Dataset not found: {file_path}")

    df = pd.read_csv(file_path)

    print("\nDataset loaded successfully!")
    return df


def validate_dataset(df: pd.DataFrame) -> None:
    """Validate the expected dataset structure."""

    expected_columns = [
        "UDI",
        "Product ID",
        "Type",
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]",
        "Machine failure",
        "TWF",
        "HDF",
        "PWF",
        "OSF",
        "RNF",
    ]

    missing_columns = [
        column for column in expected_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")

    print("Dataset structure validation passed!")


def generate_data_quality_report(df: pd.DataFrame) -> None:
    """Generate a basic data quality report."""

    report = [
        "AI4I 2020 DATA QUALITY REPORT",
        "=" * 40,
        f"Total rows: {df.shape[0]}",
        f"Total columns: {df.shape[1]}",
        f"Missing values: {df.isnull().sum().sum()}",
        f"Duplicate rows: {df.duplicated().sum()}",
        "",
        "COLUMN DATA TYPES",
        "-" * 40,
        df.dtypes.to_string(),
        "",
        "MISSING VALUES PER COLUMN",
        "-" * 40,
        df.isnull().sum().to_string(),
        "",
        "MACHINE FAILURE DISTRIBUTION",
        "-" * 40,
        df["Machine failure"].value_counts().to_string(),
    ]

    report_text = "\n".join(report)

    report_path = REPORT_DIR / "data_quality_report.txt"
    report_path.write_text(report_text, encoding="utf-8")

    print("\nData quality report saved:", report_path)


def main():
    df = load_dataset(RAW_FILE)

    validate_dataset(df)

    print("\nDataset shape:", df.shape)
    print("\nFirst five records:")
    print(df.head())

    generate_data_quality_report(df)

    print("\nTASK1 DATA INGESTION COMPLETED!")


if __name__ == "__main__":
    main()

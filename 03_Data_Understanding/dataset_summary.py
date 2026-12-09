"""
dataset_summary.py

Descriptive summary of the collected hourly air-quality dataset.
Reads:
    ../02_Raw_Data/all_cities_raw.csv

Writes:
    dataset_summary.txt
    pollutant_summary.csv
    city_summary.csv
    station_summary.csv
"""

from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR.parent / "02_Raw_Data" / "all_cities_raw.csv"
OUTPUT_DIR = BASE_DIR
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

REQUIRED_COLUMNS = [
    "station_id", "parameter_name", "unit",
    "collected_at", "value", "project_city"
]


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH, low_memory=False)

    # Standardize column labels only; source data is not modified.
    df.columns = [str(c).strip().lower() for c in df.columns]

    missing_columns = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_columns:
        raise ValueError(
            f"Missing expected columns: {missing_columns}\n"
            f"Available columns: {list(df.columns)}"
        )

    df["collected_at"] = pd.to_datetime(df["collected_at"], errors="coerce")
    df["value"] = pd.to_numeric(df["value"], errors="coerce")

    lines = []
    lines.append("AIR QUALITY DATASET SUMMARY")
    lines.append("=" * 65)
    lines.append(f"File: {DATA_PATH}")
    lines.append(f"Rows: {len(df):,}")
    lines.append(f"Columns: {len(df.columns)}")
    lines.append(f"Memory usage: {df.memory_usage(deep=True).sum() / (1024**2):.2f} MB")
    lines.append("")

    lines.append("COLUMNS AND DATA TYPES")
    lines.append("-" * 65)
    for column, dtype in df.dtypes.items():
        lines.append(f"{column}: {dtype}")
    lines.append("")

    lines.append("DATE COVERAGE")
    lines.append("-" * 65)
    valid_dates = df["collected_at"].dropna()
    if not valid_dates.empty:
        lines.append(f"First timestamp: {valid_dates.min()}")
        lines.append(f"Last timestamp:  {valid_dates.max()}")
    else:
        lines.append("No valid timestamps found.")
    lines.append(f"Invalid/missing timestamps: {df['collected_at'].isna().sum():,}")
    lines.append("")

    lines.append("CITIES")
    lines.append("-" * 65)
    for city, count in df["project_city"].value_counts(dropna=False).items():
        lines.append(f"{city}: {count:,} records")
    lines.append("")

    lines.append("POLLUTANTS")
    lines.append("-" * 65)
    for pollutant, count in df["parameter_name"].value_counts(dropna=False).items():
        lines.append(f"{pollutant}: {count:,} records")
    lines.append("")

    lines.append("STATIONS")
    lines.append("-" * 65)
    lines.append(f"Unique stations: {df['station_id'].nunique(dropna=True)}")
    for station, count in df["station_id"].value_counts(dropna=False).items():
        lines.append(f"{station}: {count:,} records")
    lines.append("")

    lines.append("NUMERIC VALUE SUMMARY")
    lines.append("-" * 65)
    lines.append(df["value"].describe().to_string())
    lines.append("")

    lines.append("RECORD COUNTS BY CITY AND POLLUTANT")
    lines.append("-" * 65)
    city_pollutant = pd.crosstab(
        df["project_city"], df["parameter_name"], margins=True
    )
    lines.append(city_pollutant.to_string())

    report_path = OUTPUT_DIR / "dataset_summary.txt"
    report_path.write_text("\n".join(lines), encoding="utf-8")

    pollutant_summary = (
        df.groupby("parameter_name", dropna=False)
        .agg(
            record_count=("value", "size"),
            valid_values=("value", "count"),
            missing_values=("value", lambda s: s.isna().sum()),
            mean=("value", "mean"),
            median=("value", "median"),
            minimum=("value", "min"),
            maximum=("value", "max"),
            standard_deviation=("value", "std"),
        )
        .reset_index()
    )
    pollutant_summary.to_csv(
        OUTPUT_DIR / "pollutant_summary.csv", index=False
    )

    city_summary = (
        df.groupby("project_city", dropna=False)
        .agg(
            record_count=("value", "size"),
            stations=("station_id", "nunique"),
            pollutants=("parameter_name", "nunique"),
            first_timestamp=("collected_at", "min"),
            last_timestamp=("collected_at", "max"),
        )
        .reset_index()
    )
    city_summary.to_csv(OUTPUT_DIR / "city_summary.csv", index=False)

    station_summary = (
        df.groupby(["project_city", "station_id"], dropna=False)
        .agg(
            record_count=("value", "size"),
            pollutants=("parameter_name", "nunique"),
            first_timestamp=("collected_at", "min"),
            last_timestamp=("collected_at", "max"),
        )
        .reset_index()
    )
    station_summary.to_csv(OUTPUT_DIR / "station_summary.csv", index=False)

    print("\n".join(lines[:18]))
    print("\nSummary files saved in:", OUTPUT_DIR)


if __name__ == "__main__":
    main()

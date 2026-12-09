"""
data_quality_analysis.py

Assesses data quality without changing the original raw dataset.

Checks:
    - Missing values
    - Invalid timestamps and numeric values
    - Negative pollutant concentrations
    - Exact duplicate rows
    - Duplicate station + timestamp + pollutant keys
    - IQR-based potential outliers

Writes:
    column_quality_report.csv
    duplicate_key_report.csv
    outlier_report.csv
    data_quality_summary.txt
    data_quality_report.xlsx (if openpyxl is installed)
"""

from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR.parent / "02_Raw_Data" / "all_cities_raw.csv"
OUTPUT_DIR = BASE_DIR

KEY_COLUMNS = ["station_id", "collected_at", "parameter_name"]
POLLUTANT_COLUMN = "parameter_name"
VALUE_COLUMN = "value"


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH, low_memory=False)
    df.columns = [str(c).strip().lower() for c in df.columns]

    required = [
        "station_id", "parameter_name", "unit",
        "collected_at", "value", "project_city"
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            f"Missing expected columns: {missing}\n"
            f"Available columns: {list(df.columns)}"
        )

    # Work on an analysis copy. The raw CSV remains unchanged.
    analysis = df.copy()
    analysis["collected_at"] = pd.to_datetime(
        analysis["collected_at"], errors="coerce"
    )
    analysis["value"] = pd.to_numeric(
        analysis["value"], errors="coerce"
    )

    # 1. Missing values by column
    missing_report = pd.DataFrame({
        "column": analysis.columns,
        "missing_count": [analysis[c].isna().sum() for c in analysis.columns],
        "missing_percent": [
            analysis[c].isna().mean() * 100 for c in analysis.columns
        ],
        "data_type": [str(analysis[c].dtype) for c in analysis.columns],
    })
    missing_report.to_csv(
        OUTPUT_DIR / "column_quality_report.csv", index=False
    )

    # 2. Exact duplicate rows
    exact_duplicate_count = int(analysis.duplicated().sum())

    # 3. Duplicate measurement keys.
    # Keep all duplicate groups in a separate report for inspection.
    key_duplicates = analysis[
        analysis.duplicated(subset=KEY_COLUMNS, keep=False)
    ].sort_values(KEY_COLUMNS)

    if not key_duplicates.empty:
        key_duplicates.to_csv(
            OUTPUT_DIR / "duplicate_key_report.csv", index=False
        )
    else:
        pd.DataFrame(columns=analysis.columns).to_csv(
            OUTPUT_DIR / "duplicate_key_report.csv", index=False
        )

    duplicate_key_rows = len(key_duplicates)
    duplicate_key_groups = (
        key_duplicates.groupby(KEY_COLUMNS, dropna=False).ngroups
        if duplicate_key_rows else 0
    )

    # 4. Invalid values and timestamps
    invalid_timestamp_count = int(analysis["collected_at"].isna().sum())
    invalid_numeric_count = int(analysis["value"].isna().sum())
    negative_value_count = int((analysis["value"] < 0).sum())

    # 5. IQR outlier screening separately for each pollutant.
    # IQR identifies potential unusual values; it does NOT prove an error.
    outlier_parts = []
    for pollutant, group in analysis.groupby(POLLUTANT_COLUMN, dropna=False):
        values = group[VALUE_COLUMN].dropna()
        if values.empty:
            continue

        q1 = values.quantile(0.25)
        q3 = values.quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        mask = (
            (group[VALUE_COLUMN] < lower)
            | (group[VALUE_COLUMN] > upper)
        )

        flagged = group.loc[mask].copy()
        if not flagged.empty:
            flagged["iqr_q1"] = q1
            flagged["iqr_q3"] = q3
            flagged["iqr_lower_bound"] = lower
            flagged["iqr_upper_bound"] = upper
            flagged["outlier_reason"] = "Outside 1.5 x IQR bounds"
            outlier_parts.append(flagged)

    if outlier_parts:
        outliers = pd.concat(outlier_parts, ignore_index=True)
    else:
        outliers = pd.DataFrame(
            columns=list(analysis.columns) + [
                "iqr_q1", "iqr_q3", "iqr_lower_bound",
                "iqr_upper_bound", "outlier_reason"
            ]
        )

    outliers.to_csv(OUTPUT_DIR / "outlier_report.csv", index=False)

    # 6. Summary report
    summary_lines = [
        "AIR QUALITY DATA QUALITY SUMMARY",
        "=" * 65,
        f"Input file: {DATA_PATH}",
        f"Total rows: {len(analysis):,}",
        f"Total columns: {len(analysis.columns)}",
        "",
        "MISSING / INVALID DATA",
        "-" * 65,
        f"Rows with invalid/missing timestamp: {invalid_timestamp_count:,}",
        f"Rows with invalid/missing numeric value: {invalid_numeric_count:,}",
        f"Negative pollutant values: {negative_value_count:,}",
        "",
        "DUPLICATES",
        "-" * 65,
        f"Exact duplicate rows: {exact_duplicate_count:,}",
        f"Rows belonging to duplicate measurement keys: {duplicate_key_rows:,}",
        f"Duplicate measurement-key groups: {duplicate_key_groups:,}",
        "",
        "POTENTIAL OUTLIERS",
        "-" * 65,
        f"Rows flagged by pollutant-wise IQR rule: {len(outliers):,}",
        "Note: IQR flags are candidates for review, not automatic errors.",
        "Do not delete genuine high-pollution events solely because they are outliers.",
        "",
        "OUTPUT FILES",
        "-" * 65,
        "column_quality_report.csv",
        "duplicate_key_report.csv",
        "outlier_report.csv",
        "data_quality_summary.txt",
    ]

    summary_path = OUTPUT_DIR / "data_quality_summary.txt"
    summary_path.write_text("\n".join(summary_lines), encoding="utf-8")

    # Optional Excel workbook with separate sheets.
    try:
        with pd.ExcelWriter(
            OUTPUT_DIR / "data_quality_report.xlsx",
            engine="openpyxl"
        ) as writer:
            missing_report.to_excel(
                writer, sheet_name="Column_Quality", index=False
            )
            key_duplicates.to_excel(
                writer, sheet_name="Duplicate_Keys", index=False
            )
            outliers.to_excel(
                writer, sheet_name="Potential_Outliers", index=False
            )
        print("Excel report saved.")
    except ImportError:
        print("openpyxl not installed; CSV and TXT reports are still saved.")

    print("\n".join(summary_lines))
    print("\nDetailed reports saved in:", OUTPUT_DIR)


if __name__ == "__main__":
    main()

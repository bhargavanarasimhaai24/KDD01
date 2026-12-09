
from pathlib import Path
import pandas as pd
import numpy as np

# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    PROJECT_ROOT
    / "06_Data_Transformation"
    / "daily_station_data.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "07_Data_Reduction"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "reduced_daily_data.csv"
EXCLUDED_FILE = OUTPUT_DIR / "excluded_daily_records.csv"
FEATURE_REPORT_FILE = OUTPUT_DIR / "feature_selection_report.csv"
SUMMARY_FILE = OUTPUT_DIR / "reduction_summary.txt"

MIN_VALID_HOURS = 18

POLLUTANTS = ["pm25", "pm10", "no2"]

# ============================================================
# FEATURE SELECTION CONFIGURATION
# ============================================================

GEOGRAPHICAL_FEATURES = [
    "project_city",
    "state",
    "station_id",
    "station_name",
    "latitude",
    "longitude"
]

TEMPORAL_FEATURES = [
    "date",
    "year",
    "month",
    "day_of_week",
    "is_weekend",
    "season"
]

POLLUTANT_FEATURES = []

for pollutant in POLLUTANTS:

    POLLUTANT_FEATURES.extend([
        f"{pollutant}_mean",
        f"{pollutant}_max",
        f"{pollutant}_min",
        f"{pollutant}_std"
    ])

QUALITY_FEATURES = [
    "average_coverage_percent",
    "total_outlier_count"
]

SELECTED_FEATURES = (
    GEOGRAPHICAL_FEATURES
    + TEMPORAL_FEATURES
    + POLLUTANT_FEATURES
    + QUALITY_FEATURES
)

print("=" * 75)
print("URBAN AIR QUALITY - DATA REDUCTION")
print("=" * 75)

# ============================================================
# STEP 1: LOAD TRANSFORMED DATASET
# ============================================================

df = pd.read_csv(INPUT_FILE)

initial_rows = len(df)
initial_columns = len(df.columns)

print(f"\nInitial records: {initial_rows:,}")
print(f"Initial features: {initial_columns}")
print(f"Initial dataset shape: {df.shape}")

# ============================================================
# STEP 2: VALIDATE INPUT DATASET
# ============================================================

required_columns = SELECTED_FEATURES + [
    "pm25_valid_hours",
    "pm10_valid_hours",
    "no2_valid_hours",
    "all_pollutants_valid"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

df["date"] = pd.to_datetime(
    df["date"],
    errors="coerce"
)

if df["date"].isna().any():
    raise ValueError("Invalid dates detected.")

if df.duplicated(
    subset=["station_id", "date"]
).any():
    raise ValueError(
        "Duplicate station-date records detected."
    )

for pollutant in POLLUTANTS:

    col = f"{pollutant}_valid_hours"

    df[col] = pd.to_numeric(
        df[col],
        errors="raise"
    )

    if not df[col].between(0, 24).all():
        raise ValueError(
            f"Invalid hourly coverage: {col}"
        )

    if not (df[col] % 1 == 0).all():
        raise ValueError(
            f"Non-integer hourly counts: {col}"
        )

# ============================================================
# STEP 3: RECORD SELECTION
# ============================================================

print("\n" + "-" * 75)
print("RECORD SELECTION")
print("-" * 75)

valid_mask = (
    (df["pm25_valid_hours"] >= MIN_VALID_HOURS)
    & (df["pm10_valid_hours"] >= MIN_VALID_HOURS)
    & (df["no2_valid_hours"] >= MIN_VALID_HOURS)
)

# Validate against the flag generated in Stage 06.

original_validity = (
    df["all_pollutants_valid"]
    .astype(str)
    .str.strip()
    .str.lower()
    .map({
        "true": True,
        "false": False,
        "1": True,
        "0": False
    })
)

if original_validity.isna().any():
    raise ValueError("Invalid daily validity flags.")

if not valid_mask.eq(original_validity).all():
    raise ValueError(
        "Coverage-based selection disagrees "
        "with Stage 06 validity flags."
    )

valid_data = df.loc[valid_mask].copy()
excluded_data = df.loc[~valid_mask].copy()

valid_rows = len(valid_data)
excluded_rows = len(excluded_data)

if valid_data.empty:
    raise ValueError("No valid daily records found.")

print(f"Valid daily records: {valid_rows:,}")
print(f"Excluded daily records: {excluded_rows:,}")

# ============================================================
# STEP 4: DOCUMENT EXCLUSION REASONS
# ============================================================

def get_exclusion_reason(row):

    reasons = []

    for pollutant in POLLUTANTS:

        hours = row[f"{pollutant}_valid_hours"]

        if hours == 0:

            reasons.append(
                f"{pollutant.upper()}: Missing"
            )

        elif hours < MIN_VALID_HOURS:

            reasons.append(
                f"{pollutant.upper()}: "
                f"Insufficient coverage ({int(hours)}/24)"
            )

    return "; ".join(reasons)


excluded_data["exclusion_reason"] = (
    excluded_data.apply(
        get_exclusion_reason,
        axis=1
    )
)

excluded_data.to_csv(
    EXCLUDED_FILE,
    index=False
)

fully_missing_days = int(
    (
        excluded_data["pm25_valid_hours"]
        + excluded_data["pm10_valid_hours"]
        + excluded_data["no2_valid_hours"]
        == 0
    ).sum()
)

partially_available_days = (
    excluded_rows - fully_missing_days
)

print(f"Fully missing station-days: {fully_missing_days:,}")

print(
    f"Partially available excluded days: "
    f"{partially_available_days:,}"
)

# ============================================================
# STEP 5: FEATURE SELECTION
# ============================================================

print("\n" + "-" * 75)
print("FEATURE SELECTION")
print("-" * 75)

removed_features = [
    col for col in df.columns
    if col not in SELECTED_FEATURES
]

reduced = valid_data[
    SELECTED_FEATURES
].copy()

final_columns = len(reduced.columns)

print(f"Original features: {initial_columns}")
print(f"Selected features: {final_columns}")
print(f"Removed features: {len(removed_features)}")

print("\nRemoved features:")

for feature in removed_features:
    print(f"  - {feature}")

# ============================================================
# STEP 6: GENERATE FEATURE SELECTION REPORT
# ============================================================

def get_feature_category(feature):

    if feature in GEOGRAPHICAL_FEATURES:
        return "Geographical"

    if feature in TEMPORAL_FEATURES:
        return "Temporal"

    if feature in POLLUTANT_FEATURES:
        return "Pollutant statistics"

    if feature in QUALITY_FEATURES:
        return "Data quality"

    return "Auxiliary or redundant"


def get_feature_reason(feature):

    if feature in GEOGRAPHICAL_FEATURES:

        return (
            "Retained for station identification, "
            "geographical analysis and warehousing"
        )

    if feature in TEMPORAL_FEATURES:

        return (
            "Retained for temporal analysis, "
            "OLAP and sequential pattern mining"
        )

    if feature in POLLUTANT_FEATURES:

        return (
            "Retained as interpretable pollution "
            "concentration statistics"
        )

    if feature in QUALITY_FEATURES:

        return (
            "Retained for data quality monitoring"
        )

    if feature == "day":

        return "Derivable from the date column"

    if feature.endswith("_valid_hours"):

        return (
            "Used during record selection; "
            "preserved in transformed dataset"
        )

    if feature.endswith("_missing_hours"):

        return "Derivable from 24 minus valid hours"

    if feature.endswith("_coverage_percent"):

        return (
            "Derivable from valid hours; "
            "overall average coverage retained"
        )

    if feature.endswith("_outlier_count"):

        return (
            "Pollutant-specific count preserved "
            "in transformed dataset; total count retained"
        )

    if feature.endswith("_is_valid"):

        return (
            "Constant True after valid-record selection"
        )

    if feature == "valid_pollutant_count":

        return "Constant 3 after record selection"

    if feature == "all_pollutants_valid":

        return "Constant True after record selection"

    return "Not required in reduced dataset"


feature_report = pd.DataFrame([
    {
        "feature_name": feature,
        "category": get_feature_category(feature),
        "decision": (
            "Retained"
            if feature in SELECTED_FEATURES
            else "Removed"
        ),
        "reason": get_feature_reason(feature)
    }
    for feature in df.columns
])

feature_report.to_csv(
    FEATURE_REPORT_FILE,
    index=False
)

# ============================================================
# STEP 7: FINAL DATA VALIDATION
# ============================================================

print("\n" + "-" * 75)
print("FINAL DATA VALIDATION")
print("-" * 75)

# Validate missing values.

missing_values = int(
    reduced.isna().sum().sum()
)

if missing_values > 0:

    print(reduced.isna().sum())

    raise ValueError(
        "Missing values detected in reduced dataset."
    )

# Validate pollutant statistics.

for col in POLLUTANT_FEATURES:

    reduced[col] = pd.to_numeric(
        reduced[col],
        errors="raise"
    )

    if not np.isfinite(reduced[col]).all():
        raise ValueError(
            f"Non-finite values detected: {col}"
        )

    if (reduced[col] < 0).any():
        raise ValueError(
            f"Negative values detected: {col}"
        )

# Validate minimum <= mean <= maximum.

for pollutant in POLLUTANTS:

    minimum = reduced[f"{pollutant}_min"]
    mean = reduced[f"{pollutant}_mean"]
    maximum = reduced[f"{pollutant}_max"]

    tolerance = 1e-8

    invalid = (
        (minimum > mean + tolerance)
        | (mean > maximum + tolerance)
    )

    if invalid.any():
        raise ValueError(
            f"Inconsistent statistics: {pollutant}"
        )

# Validate station-date uniqueness.

duplicate_keys = int(
    reduced.duplicated(
        subset=["station_id", "date"]
    ).sum()
)

if duplicate_keys > 0:
    raise ValueError(
        "Duplicate station-date keys detected."
    )

if valid_rows + excluded_rows != initial_rows:
    raise ValueError(
        "Record accounting mismatch."
    )

if len(reduced) != valid_rows:
    raise ValueError(
        "Feature selection changed record count."
    )

if reduced["station_id"].nunique() != 9:
    raise ValueError(
        "One or more monitoring stations were lost."
    )

if reduced["project_city"].nunique() != 3:
    raise ValueError(
        "One or more project cities were lost."
    )

print(f"Missing values: {missing_values}")
print(f"Duplicate station-date keys: {duplicate_keys}")
print("Pollutant statistics validation: PASSED")
print("Record accounting validation: PASSED")

# ============================================================
# STEP 8: CALCULATE REDUCTION STATISTICS
# ============================================================

final_rows = len(reduced)

record_retention = (
    final_rows / initial_rows * 100
)

record_reduction = (
    100 - record_retention
)

feature_retention = (
    final_columns / initial_columns * 100
)

feature_reduction = (
    100 - feature_retention
)

initial_cells = initial_rows * initial_columns
final_cells = final_rows * final_columns

cell_reduction = (
    1 - final_cells / initial_cells
) * 100

# ============================================================
# STEP 9: CITY-WISE REDUCTION ANALYSIS
# ============================================================

city_report = pd.DataFrame({
    "initial_records": (
        df.groupby("project_city").size()
    ),
    "retained_records": (
        reduced.groupby("project_city").size()
    )
}).fillna(0).astype(int)

city_report["excluded_records"] = (
    city_report["initial_records"]
    - city_report["retained_records"]
)

city_report["retention_percent"] = (
    city_report["retained_records"]
    / city_report["initial_records"]
    * 100
).round(2)

# ============================================================
# STEP 10: STATION-WISE REDUCTION ANALYSIS
# ============================================================

station_keys = [
    "project_city",
    "station_id",
    "station_name"
]

station_report = pd.DataFrame({
    "initial_records": (
        df.groupby(station_keys).size()
    ),
    "retained_records": (
        reduced.groupby(station_keys).size()
    )
}).fillna(0).astype(int)

station_report["excluded_records"] = (
    station_report["initial_records"]
    - station_report["retained_records"]
)

station_report["retention_percent"] = (
    station_report["retained_records"]
    / station_report["initial_records"]
    * 100
).round(2)

# ============================================================
# STEP 11: OUTLIER ACCOUNTING
# ============================================================

initial_outliers = int(
    df["total_outlier_count"].sum()
)

retained_outliers = int(
    reduced["total_outlier_count"].sum()
)

excluded_outliers = int(
    excluded_data["total_outlier_count"].sum()
)

if retained_outliers + excluded_outliers != initial_outliers:

    raise ValueError(
        "Outlier accounting mismatch."
    )

# No records are removed solely because of outliers.

# ============================================================
# STEP 12: SAVE REDUCED DATASET
# ============================================================

reduced = reduced.sort_values([
    "project_city",
    "station_id",
    "date"
]).reset_index(drop=True)

reduced.to_csv(
    OUTPUT_FILE,
    index=False,
    date_format="%Y-%m-%d"
)

# ============================================================
# STEP 13: GENERATE REDUCTION SUMMARY
# ============================================================

summary_lines = [
    "=" * 75,
    "URBAN AIR QUALITY - DATA REDUCTION SUMMARY",
    "=" * 75,
    "",
    "RECORD REDUCTION",
    "-" * 75,
    f"Initial records: {initial_rows:,}",
    f"Final records: {final_rows:,}",
    f"Excluded records: {excluded_rows:,}",
    f"Record retention: {record_retention:.2f}%",
    f"Record reduction: {record_reduction:.2f}%",
    f"Fully missing station-days: {fully_missing_days:,}",
    f"Partially available excluded days: "
    f"{partially_available_days:,}",
    "",
    "FEATURE REDUCTION",
    "-" * 75,
    f"Initial features: {initial_columns}",
    f"Final features: {final_columns}",
    f"Removed features: {len(removed_features)}",
    f"Feature retention: {feature_retention:.2f}%",
    f"Feature reduction: {feature_reduction:.2f}%",
    "",
    "OVERALL DATASET REDUCTION",
    "-" * 75,
    f"Initial shape: {initial_rows} x {initial_columns}",
    f"Final shape: {final_rows} x {final_columns}",
    f"Initial table cells: {initial_cells:,}",
    f"Final table cells: {final_cells:,}",
    f"Table cell reduction: {cell_reduction:.2f}%",
    "",
    "OUTLIER ACCOUNTING",
    "-" * 75,
    f"Initial flagged hourly readings: {initial_outliers:,}",
    f"Flagged readings in retained days: {retained_outliers:,}",
    f"Flagged readings in excluded days: {excluded_outliers:,}",
    "No records removed solely because of outlier flags.",
    "",
    "CITY-WISE REDUCTION",
    "-" * 75,
    city_report.to_string(),
    "",
    "STATION-WISE REDUCTION",
    "-" * 75,
    station_report.to_string(),
    "",
    "FINAL DATA VALIDATION",
    "-" * 75,
    f"Missing values: {missing_values}",
    f"Duplicate station-date keys: {duplicate_keys}",
    f"Monitoring stations: {reduced['station_id'].nunique()}",
    f"Cities: {reduced['project_city'].nunique()}",
    "",
    "SELECTED FEATURES",
    "-" * 75
]

summary_lines.extend(SELECTED_FEATURES)

summary_lines.extend([
    "",
    "REMOVED FEATURES",
    "-" * 75
])

summary_lines.extend(removed_features)

summary_lines.extend([
    "",
    "REDUCTION DECISIONS",
    "-" * 75,
    "1. Complete-case selection based on daily coverage.",
    "2. Minimum 18 valid hours per pollutant.",
    "3. Domain-based feature selection.",
    "4. No missing-value imputation.",
    "5. No PCA or feature projection.",
    "6. No automatic outlier removal.",
    "7. Original transformed dataset preserved.",
    "8. Excluded records saved for traceability.",
    "9. Full calendar grid remains available for "
    "sequential pattern mining."
])

SUMMARY_FILE.write_text(
    "\n".join(summary_lines),
    encoding="utf-8"
)

# ============================================================
# FINAL OUTPUT
# ============================================================

print("\n" + "=" * 75)
print("DATA REDUCTION COMPLETED")
print("=" * 75)

print(f"Initial dataset shape: {df.shape}")
print(f"Final dataset shape: {reduced.shape}")

print(f"\nInitial records: {initial_rows:,}")
print(f"Final records: {final_rows:,}")
print(f"Excluded records: {excluded_rows:,}")
print(f"Record retention: {record_retention:.2f}%")
print(f"Record reduction: {record_reduction:.2f}%")

print(f"\nInitial features: {initial_columns}")
print(f"Final features: {final_columns}")
print(f"Removed features: {len(removed_features)}")
print(f"Feature reduction: {feature_reduction:.2f}%")
print(f"Overall table cell reduction: {cell_reduction:.2f}%")

print("\nCity-wise reduction:")
print(city_report.to_string())

print("\nStation-wise reduction:")
print(station_report.to_string())

print("\nOutlier accounting:")
print(f"Initial flagged readings: {initial_outliers:,}")
print(f"Flagged readings in retained days: {retained_outliers:,}")
print(f"Flagged readings in excluded days: {excluded_outliers:,}")

print("\nFinal data validation:")
print(f"Missing values: {missing_values}")
print(f"Duplicate station-date keys: {duplicate_keys}")
print(f"Cities retained: {reduced['project_city'].nunique()}")
print(f"Stations retained: {reduced['station_id'].nunique()}")

print("\nOutput files:")
print(f"1. {OUTPUT_FILE}")
print(f"2. {EXCLUDED_FILE}")
print(f"3. {FEATURE_REPORT_FILE}")
print(f"4. {SUMMARY_FILE}")

print("\nNext stage: Final Dataset Preparation")

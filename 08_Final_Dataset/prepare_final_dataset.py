
from pathlib import Path
import pandas as pd
import numpy as np

# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

REDUCED_FILE = (
    PROJECT_ROOT
    / "07_Data_Reduction"
    / "reduced_daily_data.csv"
)

CALENDAR_FILE = (
    PROJECT_ROOT
    / "06_Data_Transformation"
    / "daily_station_data.csv"
)

INTEGRATED_FILE = (
    PROJECT_ROOT
    / "05_Data_Integration"
    / "integrated_hourly_data.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "08_Final_Dataset"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FINAL_FILE = OUTPUT_DIR / "air_quality_daily.csv"
FULL_FILE = OUTPUT_DIR / "air_quality_complete_calendar.csv"
STATION_FILE = OUTPUT_DIR / "station_dimension.csv"
DICTIONARY_FILE = OUTPUT_DIR / "data_dictionary.csv"
SUMMARY_FILE = OUTPUT_DIR / "dataset_summary.txt"
README_FILE = OUTPUT_DIR / "README.md"

START_DATE = "2023-01-01"
END_DATE = "2024-12-31"

MIN_VALID_HOURS = 18

# Set to True only after verifying the original API timezone.
TIMESTAMP_VERIFIED = True

POLLUTANTS = {
    "pm25": "PM2.5",
    "pm10": "PM10",
    "no2": "NO2"
}

STATION_COLUMNS = [
    "station_id",
    "station_name",
    "project_city",
    "state",
    "latitude",
    "longitude"
]

KEY_COLUMNS = ["station_id", "date"]

print("=" * 75)
print("URBAN AIR QUALITY - FINAL DATASET PREPARATION")
print("=" * 75)

# ============================================================
# STEP 1: LOAD DATASETS
# ============================================================

reduced = pd.read_csv(REDUCED_FILE)
calendar = pd.read_csv(CALENDAR_FILE)

# Read original units from the integrated dataset.
unit_data = pd.read_csv(
    INTEGRATED_FILE,
    usecols=["parameter_name", "unit"]
)

print(f"\nReduced dataset shape: {reduced.shape}")
print(f"Complete calendar shape: {calendar.shape}")

# ============================================================
# STEP 2: STANDARDIZE DATA TYPES
# ============================================================

def standardize_dataset(dataset):

    dataset = dataset.copy()

    dataset["date"] = pd.to_datetime(
        dataset["date"],
        errors="raise"
    ).dt.normalize()

    dataset["station_id"] = (
        dataset["station_id"]
        .astype(str)
        .str.strip()
    )

    dataset["year"] = dataset["year"].astype(int)
    dataset["month"] = dataset["month"].astype(int)
    dataset["is_weekend"] = dataset["is_weekend"].astype(int)

    return dataset.sort_values(
        ["project_city", "station_id", "date"]
    ).reset_index(drop=True)


reduced = standardize_dataset(reduced)
calendar = standardize_dataset(calendar)

# ============================================================
# STEP 3: VERIFY POLLUTANT UNITS
# ============================================================

unit_data["parameter_name"] = (
    unit_data["parameter_name"]
    .astype(str)
    .str.strip()
    .str.upper()
)

unit_data["unit"] = (
    unit_data["unit"]
    .astype(str)
    .str.strip()
)

pollutant_units = {}

print("\nPollutant units:")

for code, name in POLLUTANTS.items():

    units = (
        unit_data.loc[
            unit_data["parameter_name"] == name,
            "unit"
        ]
        .dropna()
        .unique()
    )

    if len(units) != 1:
        raise ValueError(
            f"Expected one consistent unit for {name}, "
            f"found {units}"
        )

    if str(units[0]).lower() in ["", "nan", "none"]:
        raise ValueError(
            f"Invalid unit detected for {name}"
        )

    pollutant_units[code] = units[0]

    print(f"{name}: {units[0]}")

# ============================================================
# STEP 4: VALIDATE BOTH DATASETS
# ============================================================

print("\n" + "-" * 75)
print("FINAL DATASET VALIDATION")
print("-" * 75)

expected_dates = pd.date_range(
    START_DATE,
    END_DATE,
    freq="D"
)

expected_days = len(expected_dates)
expected_calendar_rows = 9 * expected_days

for name, dataset in [
    ("Reduced dataset", reduced),
    ("Complete calendar", calendar)
]:

    if dataset.duplicated(KEY_COLUMNS).any():
        raise ValueError(
            f"Duplicate station-date keys in {name}"
        )

    if dataset["station_id"].nunique() != 9:
        raise ValueError(
            f"Incorrect station count in {name}"
        )

    if dataset["project_city"].nunique() != 3:
        raise ValueError(
            f"Incorrect city count in {name}"
        )

    if not dataset["date"].between(
        pd.Timestamp(START_DATE),
        pd.Timestamp(END_DATE)
    ).all():
        raise ValueError(
            f"Dates outside study period in {name}"
        )

    if not dataset["year"].eq(
        dataset["date"].dt.year
    ).all():
        raise ValueError(
            f"Year inconsistency in {name}"
        )

    if not dataset["month"].eq(
        dataset["date"].dt.month
    ).all():
        raise ValueError(
            f"Month inconsistency in {name}"
        )

    print(f"{name}: PASSED")

if len(calendar) != expected_calendar_rows:
    raise ValueError(
        "Unexpected complete calendar record count."
    )

# Verify that every station has every calendar date.

for station_id, group in calendar.groupby("station_id"):

    station_dates = pd.DatetimeIndex(
        group["date"].sort_values()
    )

    if not station_dates.equals(expected_dates):
        raise ValueError(
            f"Incomplete calendar for {station_id}"
        )

# Validate missing values in main dataset.

missing_values = int(
    reduced.isna().sum().sum()
)

if missing_values != 0:
    raise ValueError(
        "Missing values detected in main mining dataset."
    )

# ============================================================
# STEP 5: VERIFY REDUCED DATASET CONSISTENCY
# ============================================================

coverage_columns = [
    "pm25_valid_hours",
    "pm10_valid_hours",
    "no2_valid_hours"
]

for col in coverage_columns:

    calendar[col] = pd.to_numeric(
        calendar[col],
        errors="raise"
    )

    if not calendar[col].between(0, 24).all():
        raise ValueError(
            f"Invalid coverage counts in {col}"
        )

    if not (calendar[col] % 1 == 0).all():
        raise ValueError(
            f"Non-integer coverage counts in {col}"
        )

valid_mask = (
    calendar[coverage_columns]
    .ge(MIN_VALID_HOURS)
    .all(axis=1)
)

expected_reduced = calendar.loc[
    valid_mask,
    reduced.columns
].copy()

expected_reduced = expected_reduced.sort_values(
    KEY_COLUMNS
).reset_index(drop=True)

actual_reduced = reduced.sort_values(
    KEY_COLUMNS
).reset_index(drop=True)

pd.testing.assert_frame_equal(
    expected_reduced,
    actual_reduced,
    check_dtype=False,
    check_exact=False,
    rtol=1e-9,
    atol=1e-9
)

print("Reduced dataset consistency: PASSED")
print("Complete calendar validation: PASSED")
print(f"Main dataset missing values: {missing_values}")

# ============================================================
# STEP 6: VALIDATE POLLUTANT STATISTICS
# ============================================================

for pollutant in POLLUTANTS:

    for statistic in ["mean", "max", "min", "std"]:

        col = f"{pollutant}_{statistic}"

        reduced[col] = pd.to_numeric(
            reduced[col],
            errors="raise"
        )

        if not np.isfinite(reduced[col]).all():
            raise ValueError(
                f"Non-finite values in {col}"
            )

        if (reduced[col] < 0).any():
            raise ValueError(
                f"Negative values in {col}"
            )

    minimum = reduced[f"{pollutant}_min"]
    mean = reduced[f"{pollutant}_mean"]
    maximum = reduced[f"{pollutant}_max"]

    tolerance = 1e-8

    if (
        (minimum > mean + tolerance)
        | (mean > maximum + tolerance)
    ).any():
        raise ValueError(
            f"Inconsistent statistics for {pollutant}"
        )

print("Pollutant statistics validation: PASSED")

# ============================================================
# STEP 7: CREATE STATION DIMENSION TABLE
# ============================================================

station_dimension = (
    calendar[STATION_COLUMNS]
    .drop_duplicates()
    .sort_values(["project_city", "station_id"])
    .reset_index(drop=True)
)

if station_dimension["station_id"].duplicated().any():
    raise ValueError(
        "Conflicting station metadata detected."
    )

if len(station_dimension) != 9:
    raise ValueError(
        "Expected nine unique monitoring stations."
    )

if station_dimension.isna().any().any():
    raise ValueError(
        "Missing values in station dimension."
    )

if not station_dimension["latitude"].between(
    -90, 90
).all():
    raise ValueError("Invalid latitude values.")

if not station_dimension["longitude"].between(
    -180, 180
).all():
    raise ValueError("Invalid longitude values.")

print(f"\nStation dimension records: {len(station_dimension)}")

# ============================================================
# STEP 8: CREATE DATA DICTIONARY
# ============================================================

definitions = {}


def add_definition(
    name,
    category,
    data_type,
    unit,
    description,
    usage
):

    definitions[name] = {
        "feature_name": name,
        "category": category,
        "data_type": data_type,
        "unit": unit,
        "description": description,
        "recommended_usage": usage
    }


# Geographical attributes

add_definition(
    "station_id", "Geographical", "String", "-",
    "Unique monitoring station identifier",
    "Primary identifier and warehouse join key"
)

add_definition(
    "station_name", "Geographical", "String", "-",
    "Name of the air quality monitoring station",
    "Station identification and visualization"
)

add_definition(
    "project_city", "Geographical", "Categorical", "-",
    "City associated with the monitoring station",
    "City-wise analysis and OLAP"
)

add_definition(
    "state", "Geographical", "Categorical", "-",
    "Indian state containing the monitoring station",
    "Geographical analysis"
)

add_definition(
    "latitude", "Geographical", "Float", "Degrees",
    "Geographical latitude of monitoring station",
    "Maps and spatial analysis"
)

add_definition(
    "longitude", "Geographical", "Float", "Degrees",
    "Geographical longitude of monitoring station",
    "Maps and spatial analysis"
)

# Temporal attributes

add_definition(
    "date", "Temporal", "Date", "YYYY-MM-DD",
    "Local calendar date of daily aggregation",
    "Time-series analysis and sequence construction"
)

add_definition(
    "year", "Temporal", "Integer", "-",
    "Calendar year",
    "Year-wise aggregation"
)

add_definition(
    "month", "Temporal", "Integer", "1-12",
    "Calendar month",
    "Monthly pollution pattern analysis"
)

add_definition(
    "day", "Temporal", "Integer", "1-31",
    "Day of the month",
    "Calendar analysis"
)

add_definition(
    "day_of_week", "Temporal", "Categorical", "-",
    "Name of the weekday",
    "Weekly pollution pattern analysis"
)

add_definition(
    "is_weekend", "Temporal", "Integer", "0 or 1",
    "1 for Saturday or Sunday, otherwise 0",
    "Weekday versus weekend comparison"
)

add_definition(
    "season", "Temporal", "Categorical", "-",
    "Common calendar-based seasonal category",
    "Seasonal pollution analysis"
)

# Pollutant-specific attributes

statistic_definitions = {
    "mean": "Arithmetic mean of available hourly readings",
    "max": "Maximum observed hourly concentration",
    "min": "Minimum observed hourly concentration",
    "std": "Sample standard deviation of hourly readings"
}

for code, name in POLLUTANTS.items():

    unit = pollutant_units[code]

    for suffix, description in statistic_definitions.items():

        add_definition(
            f"{code}_{suffix}",
            "Pollutant statistics",
            "Float",
            unit,
            f"{name}: {description}",
            "Pollution analysis and candidate mining feature"
        )

    add_definition(
        f"{code}_valid_hours",
        "Data quality",
        "Integer",
        "Hours",
        f"Number of distinct observed hours for {name}",
        "Daily coverage validation"
    )

    add_definition(
        f"{code}_missing_hours",
        "Data quality",
        "Integer",
        "Hours",
        f"24 minus available hourly observations for {name}",
        "Missing observation analysis"
    )

    add_definition(
        f"{code}_coverage_percent",
        "Data quality",
        "Float",
        "%",
        f"Percentage of available hourly observations for {name}",
        "Data completeness analysis"
    )

    add_definition(
        f"{code}_outlier_count",
        "Data quality",
        "Integer",
        "Count",
        f"Number of IQR-flagged hourly readings for {name}",
        "Outlier auditing"
    )

    add_definition(
        f"{code}_is_valid",
        "Data quality",
        "Boolean",
        "-",
        f"True when {name} has at least 18 observed hours",
        "Daily pollutant validity checking"
    )

# Overall daily quality attributes

add_definition(
    "valid_pollutant_count",
    "Data quality",
    "Integer",
    "0-3",
    "Number of pollutants satisfying minimum coverage",
    "Daily record quality checking"
)

add_definition(
    "all_pollutants_valid",
    "Data quality",
    "Boolean",
    "-",
    "True when all three pollutants satisfy minimum coverage",
    "Complete-case selection"
)

add_definition(
    "total_outlier_count",
    "Data quality",
    "Integer",
    "Count",
    "Total IQR-flagged hourly readings across three pollutants",
    "Outlier auditing"
)

add_definition(
    "average_coverage_percent",
    "Data quality",
    "Float",
    "%",
    "Mean hourly coverage percentage across three pollutants",
    "Overall daily completeness analysis"
)

dictionary_records = []

for col in calendar.columns:

    if col not in definitions:
        raise ValueError(
            f"Missing data dictionary definition: {col}"
        )

    record = definitions[col].copy()

    record["in_main_dataset"] = (
        "Yes" if col in reduced.columns else "No"
    )

    record["in_complete_calendar"] = "Yes"

    record["in_station_dimension"] = (
        "Yes"
        if col in station_dimension.columns
        else "No"
    )

    record["main_dataset_missing_values"] = (
        int(reduced[col].isna().sum())
        if col in reduced.columns
        else "Not applicable"
    )

    record["calendar_missing_values"] = int(
        calendar[col].isna().sum()
    )

    dictionary_records.append(record)

data_dictionary = pd.DataFrame(dictionary_records)

print(f"Documented features: {len(data_dictionary)}")

# ============================================================
# STEP 9: GENERATE DATASET STATISTICS
# ============================================================

total_calendar_records = len(calendar)
total_valid_records = len(reduced)

excluded_records = (
    total_calendar_records - total_valid_records
)

retention_percent = (
    total_valid_records
    / total_calendar_records
    * 100
)

city_summary = pd.DataFrame({
    "calendar_records": (
        calendar.groupby("project_city").size()
    ),
    "valid_records": (
        reduced.groupby("project_city").size()
    )
}).fillna(0).astype(int)

city_summary["excluded_records"] = (
    city_summary["calendar_records"]
    - city_summary["valid_records"]
)

city_summary["retention_percent"] = (
    city_summary["valid_records"]
    / city_summary["calendar_records"]
    * 100
).round(2)

station_summary = (
    reduced.groupby(
        ["project_city", "station_id", "station_name"]
    )
    .agg(
        valid_days=("date", "size"),
        first_date=("date", "min"),
        last_date=("date", "max"),
        average_coverage=(
            "average_coverage_percent", "mean"
        )
    )
)

station_summary["retention_percent"] = (
    station_summary["valid_days"]
    / expected_days
    * 100
).round(2)

mean_columns = [
    "pm25_mean",
    "pm10_mean",
    "no2_mean"
]

pollutant_summary = (
    reduced[mean_columns]
    .describe()
    .round(3)
)

timestamp_status = (
    "Verified"
    if TIMESTAMP_VERIFIED
    else "Unverified - provisional UTC interpretation"
)

# ============================================================
# STEP 10: SAVE FINAL DATASETS
# ============================================================

reduced.to_csv(
    FINAL_FILE,
    index=False,
    date_format="%Y-%m-%d"
)

calendar.to_csv(
    FULL_FILE,
    index=False,
    date_format="%Y-%m-%d"
)

station_dimension.to_csv(
    STATION_FILE,
    index=False
)

data_dictionary.to_csv(
    DICTIONARY_FILE,
    index=False
)

# ============================================================
# STEP 11: GENERATE FINAL DATASET SUMMARY
# ============================================================

summary_lines = [
    "=" * 75,
    "URBAN AIR QUALITY - FINAL DATASET SUMMARY",
    "=" * 75,
    "",
    "PROJECT INFORMATION",
    "-" * 75,
    "Project: Urban Air Quality Pattern Discovery "
    "and Pollution Risk Analysis Using Data Mining",
    "Source: XKDR India Air Quality Database",
    f"Study period: {START_DATE} to {END_DATE}",
    f"Study duration: {expected_days} days",
    f"Timestamp status: {timestamp_status}",
    "Cities: Bengaluru, Chennai, Hyderabad",
    "Monitoring stations: 9",
    "Pollutants: PM2.5, PM10, NO2",
    "",
    "POLLUTANT UNITS",
    "-" * 75
]

for code, name in POLLUTANTS.items():

    summary_lines.append(
        f"{name}: {pollutant_units[code]}"
    )

summary_lines.extend([
    "",
    "MAIN MINING DATASET",
    "-" * 75,
    f"Records: {total_valid_records:,}",
    f"Features: {len(reduced.columns)}",
    f"Missing values: {missing_values}",
    f"Duplicate station-date keys: "
    f"{reduced.duplicated(KEY_COLUMNS).sum()}",
    "",
    "COMPLETE CALENDAR DATASET",
    "-" * 75,
    f"Records: {total_calendar_records:,}",
    f"Features: {len(calendar.columns)}",
    f"Valid station-days: {total_valid_records:,}",
    f"Incomplete station-days: {excluded_records:,}",
    f"Main dataset retention: {retention_percent:.2f}%",
    f"Minimum valid hours per pollutant: {MIN_VALID_HOURS}",
    "",
    "CITY-WISE DISTRIBUTION",
    "-" * 75,
    city_summary.to_string(),
    "",
    "STATION-WISE DISTRIBUTION",
    "-" * 75,
    station_summary.to_string(),
    "",
    "DAILY POLLUTANT DESCRIPTIVE STATISTICS",
    "-" * 75,
    pollutant_summary.to_string(),
    "",
    "DATA PREPROCESSING TECHNIQUES",
    "-" * 75,
    "1. API-based data acquisition.",
    "2. Data understanding and exploratory analysis.",
    "3. Missing-value and duplicate validation.",
    "4. IQR-based potential outlier identification.",
    "5. Many-to-one station metadata integration.",
    "6. Hourly-to-daily aggregation.",
    "7. Coverage-based daily validity assessment.",
    "8. Long-to-wide pivot transformation.",
    "9. Temporal feature extraction.",
    "10. Complete-case record selection.",
    "11. Domain-based feature selection.",
    "",
    "LIMITATIONS",
    "-" * 75,
    "1. Complete-case selection may introduce sampling bias.",
    "2. Missing daily values have not been imputed.",
    "3. Potential outliers are retained.",
    "4. Common seasonal categories may not fully capture "
    "city-specific monsoon patterns.",
    "5. Daily averages use available hourly readings.",
    "6. Minimum 75% coverage is a project-defined threshold.",
    f"7. Timestamp convention: {timestamp_status}.",
    "8. No AQI or health-risk labels have been generated.",
    "",
    "FINAL VALIDATION",
    "-" * 75,
    "Station-date uniqueness: PASSED",
    "Complete calendar validation: PASSED",
    "Reduced dataset consistency: PASSED",
    "Pollutant statistics validation: PASSED",
    "Station metadata validation: PASSED"
])

SUMMARY_FILE.write_text(
    "\n".join(summary_lines),
    encoding="utf-8"
)

# ============================================================
# STEP 12: GENERATE README DOCUMENTATION
# ============================================================

readme = f"""# Urban Air Quality - Final Dataset

## Project

Urban Air Quality Pattern Discovery and Pollution Risk
Analysis Using Data Mining.

## Data Source

XKDR India Air Quality Database
https://airquality.xkdr.org

## Dataset Scope

- Cities: Bengaluru, Hyderabad and Chennai
- Monitoring stations: 9
- Study period: {START_DATE} to {END_DATE}
- Study duration: {expected_days} days
- Pollutants: PM2.5, PM10 and NO2
- Granularity: Daily, per monitoring station
- Timestamp status: {timestamp_status}

## Available Files

| File | Records | Columns |
|---|---:|---:|
| air_quality_daily.csv | {len(reduced)} | {len(reduced.columns)} |
| air_quality_complete_calendar.csv | {len(calendar)} | {len(calendar.columns)} |
| station_dimension.csv | {len(station_dimension)} | {len(station_dimension.columns)} |
| data_dictionary.csv | {len(data_dictionary)} | {len(data_dictionary.columns)} |

The dataset_summary.txt file contains detailed statistics
and validation results.

## Main Mining Dataset

air_quality_daily.csv contains daily station records where
all three pollutants have at least 18 observed hours.

- Missing values: {missing_values}
- Duplicate station-date keys: 0
- No artificial imputation
- No global standardization
- No automatic outlier removal

## Complete Calendar Dataset

air_quality_complete_calendar.csv preserves every date
for every monitoring station.

Daily concentration statistics are missing when fewer
than 18 distinct hourly observations are available.

This dataset preserves temporal gaps and coverage
information.

## Member 2 - Recommended Usage

### Data Warehouse and OLAP

Use air_quality_complete_calendar.csv and
station_dimension.csv.

Preserve missing concentrations as NULL rather than zero.

Use station_id as the station dimension key.

Use station_id and date together as the daily fact key.

Report valid observation counts alongside averages.

### Apriori and FP-Growth

Use air_quality_daily.csv.

Discretize pollutant concentrations into meaningful
categories before constructing transactions.

Document the selected thresholds.

### PrefixSpan

Use air_quality_complete_calendar.csv.

Construct sequences separately for each station and
respect chronological order.

For consecutive-day pattern analysis, split sequences
at incomplete days instead of joining nonconsecutive
dates.

Standard PrefixSpan permits gaps within a sequence.
Use a contiguous-pattern or gap-constrained method if
the research question requires strictly consecutive events.

## Member 3 - Recommended Usage

### Clustering

Use air_quality_daily.csv.

Suggested initial features:

- pm25_mean
- pm10_mean
- no2_mean

Apply StandardScaler before distance-based clustering.

Additional pollutant statistics may be evaluated
separately.

Do not treat station IDs as numerical model features.

### Classification

Define and document the pollution-risk target first.

If the target is derived from current pollutant
concentrations, do not use the same concentrations
or direct derivatives to claim predictive performance.

For future-day prediction, use historical features
and chronological train-test splitting.

Fit preprocessing operations on training data only.

### Dashboard

Use both datasets to display pollution trends,
geographical patterns and data completeness.

## Important Notes

- Potential outliers are retained because they may
  represent genuine pollution events.
- The minimum coverage threshold is a project-defined
  data quality rule, not a verified regulatory standard.
- Complete-case selection may introduce sampling bias.
- Seasonal categories use a common calendar convention.
- The original timestamp convention must be verified
  before the dataset is treated as definitive.
- No AQI or pollution-risk target is included.
- Pollutant units are documented in data_dictionary.csv.

## Reproduction

From the project root, execute:

python 08_Final_Dataset/prepare_final_dataset.py

## Data Preparation

Member 1 - Data acquisition, understanding, cleaning,
integration, transformation, reduction and final
dataset preparation.
"""

README_FILE.write_text(
    readme,
    encoding="utf-8"
)

# ============================================================
# FINAL OUTPUT
# ============================================================

print("\n" + "=" * 75)
print("FINAL DATASET PREPARATION COMPLETED")
print("=" * 75)

print(f"Main mining dataset: {reduced.shape}")
print(f"Complete calendar dataset: {calendar.shape}")
print(f"Station dimension: {station_dimension.shape}")
print(f"Documented features: {len(data_dictionary)}")

print(f"\nValid daily records: {total_valid_records:,}")
print(f"Incomplete daily records: {excluded_records:,}")
print(f"Record retention: {retention_percent:.2f}%")

print("\nCity-wise distribution:")
print(city_summary.to_string())

print("\nPollutant descriptive statistics:")
print(pollutant_summary.to_string())

print("\nFinal validation:")
print(f"Missing values in main dataset: {missing_values}")
print("Duplicate station-date keys: 0")
print("All nine stations retained: PASSED")
print("All three cities retained: PASSED")
print("Dataset consistency: PASSED")

print(f"\nTimestamp status: {timestamp_status}")

print("\nOutput files:")

for i, file in enumerate([
    FINAL_FILE,
    FULL_FILE,
    STATION_FILE,
    DICTIONARY_FILE,
    SUMMARY_FILE,
    README_FILE
], start=1):

    print(f"{i}. {file}")

print("\nMEMBER 1 IMPLEMENTATION COMPLETED")

if not TIMESTAMP_VERIFIED:

    print(
        "NOTE: Dataset handover remains provisional "
        "until the original timestamp convention is verified."
    )
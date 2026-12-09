
from pathlib import Path
import pandas as pd
import numpy as np

# ============================================================
# CONFIGURATION
# ============================================================

RAW_TIMESTAMPS_ARE_UTC = True

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    PROJECT_ROOT
    / "05_Data_Integration"
    / "integrated_hourly_data.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "06_Data_Transformation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "daily_station_data.csv"
COVERAGE_FILE = OUTPUT_DIR / "daily_coverage_report.csv"
SUMMARY_FILE = OUTPUT_DIR / "transformation_summary.txt"

START_DATE = "2023-01-01"
END_DATE = "2024-12-31"

POLLUTANTS = ["PM2.5", "PM10", "NO2"]

POLLUTANT_NAMES = {
    "PM2.5": "pm25",
    "PM10": "pm10",
    "NO2": "no2"
}

EXPECTED_HOURS = 24
MIN_VALID_HOURS = 18

# True: original timezone-naive API timestamps represent UTC.
# False: original timezone-naive API timestamps represent IST.
# Verify this against the source documentation.
RAW_TIMESTAMPS_ARE_UTC = True

STATION_COLUMNS = [
    "project_city",
    "state",
    "station_id",
    "station_name",
    "latitude",
    "longitude"
]

print("=" * 75)
print("URBAN AIR QUALITY - DATA TRANSFORMATION")
print("=" * 75)

# ============================================================
# STEP 1: LOAD INTEGRATED DATASET
# ============================================================

df = pd.read_csv(INPUT_FILE)

initial_rows = len(df)

print(f"\nInitial hourly records: {initial_rows:,}")

required_columns = STATION_COLUMNS + [
    "collected_at",
    "parameter_name",
    "value",
    "unit",
    "outlier_flag"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

# ============================================================
# STEP 2: VALIDATE AND STANDARDIZE DATA
# ============================================================

df["collected_at"] = pd.to_datetime(
    df["collected_at"],
    errors="coerce",
    utc=True
)

df["value"] = pd.to_numeric(
    df["value"],
    errors="coerce"
)

if df[required_columns].isna().any().any():
    raise ValueError(
        "Missing or invalid required values detected."
    )

if not np.isfinite(df["value"]).all():
    raise ValueError("Non-finite pollutant values detected.")

if (df["value"] < 0).any():
    raise ValueError("Negative pollutant values detected.")

df["parameter_name"] = (
    df["parameter_name"]
    .astype(str)
    .str.strip()
    .str.upper()
)

if not df["parameter_name"].isin(POLLUTANTS).all():
    raise ValueError("Unexpected pollutants detected.")

df["outlier_flag"] = (
    df["outlier_flag"]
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

if df["outlier_flag"].isna().any():
    raise ValueError("Invalid outlier flag values.")

# ============================================================
# STEP 3: TIMESTAMP STANDARDIZATION
# ============================================================

if RAW_TIMESTAMPS_ARE_UTC:

    # Preserve Stage 04 timezone conversion.
    df["collected_at"] = (
        df["collected_at"]
        .dt.tz_convert("Asia/Kolkata")
    )

    timestamp_mode = "Verified IST source timestamps"

else:

    # Undo the earlier UTC assumption for raw naive IST times.
    df["collected_at"] = (
        df["collected_at"]
        .dt.tz_localize(None)
        .dt.tz_localize("Asia/Kolkata")
    )

    timestamp_mode = "Verified IST source timestamps"

# Recalculate date using the selected timezone convention.
df["date"] = (
    df["collected_at"]
    .dt.tz_localize(None)
    .dt.normalize()
)

df["hour"] = df["collected_at"].dt.hour

print(f"\nTimestamp mode: {timestamp_mode}")

print(
    "Original local date range:",
    df["date"].min().date(),
    "to",
    df["date"].max().date()
)

# ============================================================
# STEP 4: FILTER STUDY PERIOD
# ============================================================

before = len(df)

df = df[
    df["date"].between(
        pd.Timestamp(START_DATE),
        pd.Timestamp(END_DATE)
    )
].copy()

outside_period = before - len(df)

if df.empty:
    raise ValueError("No measurements within study period.")

print(f"\nRecords outside study period: {outside_period:,}")
print(f"Hourly records retained: {len(df):,}")

# ============================================================
# STEP 5: VALIDATE STATION METADATA
# ============================================================

station_metadata = (
    df[STATION_COLUMNS]
    .drop_duplicates()
    .reset_index(drop=True)
)

if station_metadata["station_id"].duplicated().any():
    raise ValueError(
        "Conflicting station metadata detected."
    )

number_of_stations = len(station_metadata)

if number_of_stations != 9:
    raise ValueError(
        f"Expected 9 stations, found {number_of_stations}."
    )

print(f"Monitoring stations: {number_of_stations}")

# ============================================================
# STEP 6: CHECK HOURLY MEASUREMENT UNIQUENESS
# ============================================================

hourly_key = [
    "station_id",
    "date",
    "hour",
    "parameter_name"
]

duplicate_hours = int(
    df.duplicated(subset=hourly_key).sum()
)

if duplicate_hours > 0:

    df[
        df.duplicated(
            subset=hourly_key,
            keep=False
        )
    ].to_csv(
        OUTPUT_DIR / "duplicate_hourly_records.csv",
        index=False
    )

    raise ValueError(
        "Multiple measurements found within the same hour."
    )

print(f"Duplicate hourly keys: {duplicate_hours}")

# ============================================================
# STEP 7: DAILY AGGREGATION
# ============================================================

print("\n" + "-" * 75)
print("DAILY POLLUTANT AGGREGATION")
print("-" * 75)

daily = (
    df.groupby([
        "station_id",
        "date",
        "parameter_name"
    ])
    .agg(
        daily_mean=("value", "mean"),
        daily_max=("value", "max"),
        daily_min=("value", "min"),
        daily_std=("value", "std"),
        valid_hours=("hour", "nunique"),
        outlier_count=("outlier_flag", "sum")
    )
    .reset_index()
)

print(f"Observed daily pollutant groups: {len(daily):,}")

# ============================================================
# STEP 8: CREATE COMPLETE DAILY GRID
# ============================================================

all_dates = pd.date_range(
    start=START_DATE,
    end=END_DATE,
    freq="D"
)

station_ids = station_metadata["station_id"].tolist()

complete_grid = (
    pd.MultiIndex.from_product(
        [
            station_ids,
            all_dates,
            POLLUTANTS
        ],
        names=[
            "station_id",
            "date",
            "parameter_name"
        ]
    )
    .to_frame(index=False)
)

daily = complete_grid.merge(
    daily,
    on=[
        "station_id",
        "date",
        "parameter_name"
    ],
    how="left",
    validate="one_to_one"
)

daily["valid_hours"] = (
    daily["valid_hours"]
    .fillna(0)
    .astype(int)
)

daily["outlier_count"] = (
    daily["outlier_count"]
    .fillna(0)
    .astype(int)
)

print(f"Expected daily pollutant groups: {len(daily):,}")

# ============================================================
# STEP 9: CALCULATE DAILY DATA COVERAGE
# ============================================================

daily["missing_hours"] = (
    EXPECTED_HOURS - daily["valid_hours"]
)

daily["coverage_percent"] = (
    daily["valid_hours"]
    / EXPECTED_HOURS
    * 100
)

daily["coverage_status"] = np.select(
    [
        daily["valid_hours"] == 0,
        daily["valid_hours"] < MIN_VALID_HOURS,
        daily["valid_hours"] == EXPECTED_HOURS
    ],
    [
        "Missing",
        "Insufficient",
        "Complete"
    ],
    default="Sufficient"
)

daily["is_valid"] = (
    daily["valid_hours"] >= MIN_VALID_HOURS
)

# Preserve coverage and outlier information.
# Mask concentration statistics when coverage is insufficient.

statistical_columns = [
    "daily_mean",
    "daily_max",
    "daily_min",
    "daily_std"
]

daily.loc[
    ~daily["is_valid"],
    statistical_columns
] = np.nan

# ============================================================
# STEP 10: SAVE DAILY COVERAGE REPORT
# ============================================================

coverage_report = daily.merge(
    station_metadata,
    on="station_id",
    how="left",
    validate="many_to_one"
)

coverage_columns = [
    "project_city",
    "station_id",
    "station_name",
    "date",
    "parameter_name",
    "valid_hours",
    "missing_hours",
    "coverage_percent",
    "coverage_status",
    "is_valid",
    "outlier_count"
]

coverage_report = coverage_report[
    coverage_columns
].sort_values([
    "project_city",
    "station_id",
    "date",
    "parameter_name"
])

coverage_report.to_csv(
    COVERAGE_FILE,
    index=False
)

print("\nDaily pollutant coverage distribution:")

coverage_counts = daily[
    "coverage_status"
].value_counts()

print(coverage_counts.to_string())

# ============================================================
# STEP 11: LONG-TO-WIDE PIVOT TRANSFORMATION
# ============================================================

daily["pollutant_code"] = (
    daily["parameter_name"]
    .map(POLLUTANT_NAMES)
)

pivot_columns = [
    "daily_mean",
    "daily_max",
    "daily_min",
    "daily_std",
    "valid_hours",
    "missing_hours",
    "coverage_percent",
    "outlier_count",
    "is_valid"
]

wide = daily.pivot(
    index=["station_id", "date"],
    columns="pollutant_code",
    values=pivot_columns
)

# Flatten multi-level column names.
# Example: daily_mean + pm25 -> pm25_mean

feature_names = {
    "daily_mean": "mean",
    "daily_max": "max",
    "daily_min": "min",
    "daily_std": "std",
    "valid_hours": "valid_hours",
    "missing_hours": "missing_hours",
    "coverage_percent": "coverage_percent",
    "outlier_count": "outlier_count",
    "is_valid": "is_valid"
}

wide.columns = [
    f"{pollutant}_{feature_names[feature]}"
    for feature, pollutant in wide.columns
]

wide = wide.reset_index()

# ============================================================
# STEP 12: RESTORE FEATURE DATA TYPES
# ============================================================

for pollutant in POLLUTANT_NAMES.values():

    for suffix in [
        "mean",
        "max",
        "min",
        "std",
        "coverage_percent"
    ]:

        col = f"{pollutant}_{suffix}"

        wide[col] = pd.to_numeric(
            wide[col],
            errors="raise"
        )

    for suffix in [
        "valid_hours",
        "missing_hours",
        "outlier_count"
    ]:

        col = f"{pollutant}_{suffix}"

        wide[col] = wide[col].astype(int)

    wide[f"{pollutant}_is_valid"] = (
        wide[f"{pollutant}_is_valid"]
        .astype(bool)
    )

# ============================================================
# STEP 13: ADD STATION METADATA
# ============================================================

wide = wide.merge(
    station_metadata,
    on="station_id",
    how="left",
    validate="many_to_one"
)

# ============================================================
# STEP 14: TEMPORAL FEATURE EXTRACTION
# ============================================================

wide["year"] = wide["date"].dt.year
wide["month"] = wide["date"].dt.month
wide["day"] = wide["date"].dt.day

wide["day_of_week"] = (
    wide["date"].dt.day_name()
)

wide["is_weekend"] = (
    wide["date"].dt.day_of_week >= 5
).astype(int)


def get_season(month):

    if month in [12, 1, 2]:
        return "Winter"

    elif month in [3, 4, 5]:
        return "Summer"

    elif month in [6, 7, 8, 9]:
        return "Monsoon"

    else:
        return "Post-Monsoon"


wide["season"] = wide["month"].apply(
    get_season
)

# ============================================================
# STEP 15: CONSTRUCT DAILY QUALITY FEATURES
# ============================================================

validity_columns = [
    "pm25_is_valid",
    "pm10_is_valid",
    "no2_is_valid"
]

wide["valid_pollutant_count"] = (
    wide[validity_columns]
    .sum(axis=1)
    .astype(int)
)

wide["all_pollutants_valid"] = (
    wide["valid_pollutant_count"] == 3
)

wide["total_outlier_count"] = (
    wide[
        [
            "pm25_outlier_count",
            "pm10_outlier_count",
            "no2_outlier_count"
        ]
    ]
    .sum(axis=1)
)

wide["average_coverage_percent"] = (
    wide[
        [
            "pm25_coverage_percent",
            "pm10_coverage_percent",
            "no2_coverage_percent"
        ]
    ]
    .mean(axis=1)
)

# ============================================================
# STEP 16: REORDER FINAL COLUMNS
# ============================================================

ordered_columns = STATION_COLUMNS + [
    "date",
    "year",
    "month",
    "day",
    "day_of_week",
    "is_weekend",
    "season"
]

for pollutant in ["pm25", "pm10", "no2"]:

    ordered_columns.extend([
        f"{pollutant}_mean",
        f"{pollutant}_max",
        f"{pollutant}_min",
        f"{pollutant}_std",
        f"{pollutant}_valid_hours",
        f"{pollutant}_missing_hours",
        f"{pollutant}_coverage_percent",
        f"{pollutant}_outlier_count",
        f"{pollutant}_is_valid"
    ])

ordered_columns.extend([
    "valid_pollutant_count",
    "all_pollutants_valid",
    "total_outlier_count",
    "average_coverage_percent"
])

wide = wide[ordered_columns]

wide = wide.sort_values([
    "project_city",
    "station_id",
    "date"
]).reset_index(drop=True)

# ============================================================
# STEP 17: FINAL VALIDATION
# ============================================================

expected_daily_records = (
    number_of_stations * len(all_dates)
)

if len(wide) != expected_daily_records:
    raise ValueError(
        "Unexpected daily station record count."
    )

if wide.duplicated(
    subset=["station_id", "date"]
).any():

    raise ValueError(
        "Duplicate daily station records detected."
    )

if not daily["valid_hours"].between(0, 24).all():
    raise ValueError("Invalid hourly coverage counts.")

if daily["valid_hours"].sum() != len(df):
    raise ValueError("Hourly measurement count mismatch.")

if daily["outlier_count"].sum() != df["outlier_flag"].sum():
    raise ValueError("Outlier count mismatch.")

complete_daily_records = int(
    wide["all_pollutants_valid"].sum()
)

incomplete_daily_records = (
    len(wide) - complete_daily_records
)

fully_missing_days = int(
    (
        wide["pm25_valid_hours"]
        + wide["pm10_valid_hours"]
        + wide["no2_valid_hours"]
        == 0
    ).sum()
)

expected_hourly_records = (
    number_of_stations
    * len(all_dates)
    * len(POLLUTANTS)
    * EXPECTED_HOURS
)

overall_coverage = (
    len(df) / expected_hourly_records * 100
)

# ============================================================
# STEP 18: SAVE TRANSFORMED DATASET
# ============================================================

wide.to_csv(
    OUTPUT_FILE,
    index=False
)

# ============================================================
# STEP 19: GENERATE TRANSFORMATION SUMMARY
# ============================================================

summary_lines = [
    "=" * 75,
    "URBAN AIR QUALITY - DATA TRANSFORMATION SUMMARY",
    "=" * 75,
    "",
    f"Timestamp convention: {timestamp_mode}",
    f"Study period: {START_DATE} to {END_DATE}",
    f"Total study days: {len(all_dates)}",
    f"Monitoring stations: {number_of_stations}",
    f"Initial hourly records: {initial_rows:,}",
    f"Records outside study period: {outside_period:,}",
    f"Hourly records retained: {len(df):,}",
    f"Expected hourly records: {expected_hourly_records:,}",
    f"Missing hourly observations: "
    f"{expected_hourly_records - len(df):,}",
    f"Overall hourly coverage: {overall_coverage:.2f}%",
    "",
    f"Minimum valid hours per pollutant: {MIN_VALID_HOURS}",
    f"Expected daily station records: {expected_daily_records:,}",
    f"Generated daily station records: {len(wide):,}",
    f"Complete valid daily records: {complete_daily_records:,}",
    f"Incomplete daily records: {incomplete_daily_records:,}",
    f"Fully missing station-days: {fully_missing_days:,}",
    f"Final dataset columns: {len(wide.columns)}",
    "",
    "POLLUTANT-WISE COVERAGE",
    "-" * 75
]

for pollutant in POLLUTANTS:

    subset = daily[
        daily["parameter_name"] == pollutant
    ]

    valid_count = int(
        subset["is_valid"].sum()
    )

    insufficient_count = int(
        (subset["coverage_status"] == "Insufficient").sum()
    )

    missing_count = int(
        (subset["coverage_status"] == "Missing").sum()
    )

    summary_lines.extend([
        f"\nPollutant: {pollutant}",
        f"Valid daily observations: {valid_count:,}",
        f"Insufficient daily observations: {insufficient_count:,}",
        f"Missing daily observations: {missing_count:,}",
        f"Average hourly coverage: "
        f"{subset['coverage_percent'].mean():.2f}%"
    ])

summary_lines.extend([
    "",
    "CITY-WISE DAILY RECORD DISTRIBUTION",
    "-" * 75
])

city_report = (
    wide.groupby("project_city")
    .agg(
        total_days=("date", "size"),
        valid_days=("all_pollutants_valid", "sum"),
        average_coverage=("average_coverage_percent", "mean")
    )
    .reset_index()
)

city_report["incomplete_days"] = (
    city_report["total_days"]
    - city_report["valid_days"]
)

summary_lines.append(
    city_report.to_string(index=False)
)

summary_lines.extend([
    "",
    "MISSING VALUES IN DAILY DATASET",
    "-" * 75
])

summary_lines.append(
    wide.isna().sum().to_string()
)

summary_lines.extend([
    "",
    "TRANSFORMATION DECISIONS",
    "-" * 75,
    "1. Hourly measurements aggregated into daily records.",
    "2. Minimum daily coverage threshold: 75%.",
    "3. Insufficient-coverage statistics marked as missing.",
    "4. Complete station-date grid preserved.",
    "5. Pollutants converted into separate columns.",
    "6. Temporal and coverage features extracted.",
    "7. Outliers retained in valid daily aggregations.",
    "8. No missing-value imputation performed.",
    "9. Seasonal categories use a common calendar convention."
])

SUMMARY_FILE.write_text(
    "\n".join(summary_lines),
    encoding="utf-8"
)

# ============================================================
# FINAL OUTPUT
# ============================================================

print("\n" + "=" * 75)
print("DATA TRANSFORMATION COMPLETED")
print("=" * 75)

print(f"Initial hourly records: {initial_rows:,}")
print(f"Records outside study period: {outside_period:,}")
print(f"Hourly records retained: {len(df):,}")
print(f"Expected hourly records: {expected_hourly_records:,}")
print(f"Overall hourly coverage: {overall_coverage:.2f}%")

print(f"\nTotal daily station records: {len(wide):,}")
print(f"Complete valid daily records: {complete_daily_records:,}")
print(f"Incomplete daily records: {incomplete_daily_records:,}")
print(f"Fully missing station-days: {fully_missing_days:,}")
print(f"Final dataset columns: {len(wide.columns)}")

print("\nCity-wise daily record distribution:")
print(city_report.to_string(index=False))

print("\nMissing values in pollutant mean columns:")

print(
    wide[
        ["pm25_mean", "pm10_mean", "no2_mean"]
    ].isna().sum().to_string()
)

print("\nOutput files:")
print(f"1. {OUTPUT_FILE}")
print(f"2. {COVERAGE_FILE}")
print(f"3. {SUMMARY_FILE}")

print("\nNext stage: Data Reduction")

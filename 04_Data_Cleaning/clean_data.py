from pathlib import Path
import pandas as pd

# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    PROJECT_ROOT / "02_Raw_Data" / "all_cities_raw.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "04_Data_Cleaning"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "cleaned_hourly_data.csv"
SUMMARY_FILE = OUTPUT_DIR / "cleaning_summary.txt"
REPORT_FILE = OUTPUT_DIR / "cleaning_report.csv"

POLLUTANTS = ["PM2.5", "PM10", "NO2"]

REQUIRED_COLUMNS = [
    "station_id",
    "parameter_name",
    "unit",
    "collected_at",
    "value",
    "project_city"
]

report = []

print("=" * 75)
print("URBAN AIR QUALITY - DATA CLEANING")
print("=" * 75)

# ============================================================
# STEP 1: LOAD DATASET
# ============================================================

df = pd.read_csv(INPUT_FILE)

initial_rows = len(df)

print(f"\nInitial records: {initial_rows:,}")

missing_columns = [
    col for col in REQUIRED_COLUMNS
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

# ============================================================
# STEP 2: STANDARDIZE TEXT COLUMNS
# ============================================================

text_columns = [
    "station_id",
    "parameter_name",
    "unit",
    "project_city"
]

for col in text_columns:
    df[col] = df[col].astype("string").str.strip()
    df[col] = df[col].replace("", pd.NA)

df["parameter_name"] = df["parameter_name"].str.upper()

# ============================================================
# STEP 3: VALIDATE DATA TYPES
# ============================================================

df["collected_at"] = pd.to_datetime(
    df["collected_at"],
    errors="coerce"
).dt.tz_localize("Asia/Kolkata")

df["value"] = pd.to_numeric(
    df["value"],
    errors="coerce"
)

# ============================================================
# STEP 4: HANDLE MISSING AND INVALID VALUES
# ============================================================

before = len(df)

df = df.dropna(subset=REQUIRED_COLUMNS).copy()

invalid_removed = before - len(df)

report.append({
    "operation": "Missing or invalid records removed",
    "count": invalid_removed
})

print(f"Missing/invalid records removed: {invalid_removed:,}")

# ============================================================
# STEP 5: FILTER REQUIRED POLLUTANTS
# ============================================================

before = len(df)

df = df[df["parameter_name"].isin(POLLUTANTS)].copy()

unwanted_removed = before - len(df)

report.append({
    "operation": "Unwanted pollutant records removed",
    "count": unwanted_removed
})

print(f"Unwanted pollutant records removed: {unwanted_removed:,}")

# ============================================================
# STEP 6: REMOVE NEGATIVE AND NON-FINITE VALUES
# ============================================================

before = len(df)

df = df[
    (df["value"] >= 0) &
    (df["value"] < float("inf"))
].copy()

negative_removed = before - len(df)

report.append({
    "operation": "Negative or non-finite readings removed",
    "count": negative_removed
})

print(f"Negative/non-finite readings removed: {negative_removed:,}")

# ============================================================
# STEP 7: REMOVE EXACT DUPLICATES
# ============================================================

before = len(df)

df = df.drop_duplicates().copy()

exact_duplicates = before - len(df)

report.append({
    "operation": "Exact duplicates removed",
    "count": exact_duplicates
})

print(f"Exact duplicates removed: {exact_duplicates:,}")

# ============================================================
# STEP 8: VALIDATE DUPLICATE MEASUREMENT KEYS
# ============================================================

measurement_key = [
    "station_id",
    "collected_at",
    "parameter_name"
]

duplicate_records = df[
    df.duplicated(
        subset=measurement_key,
        keep=False
    )
].copy()

if not duplicate_records.empty:

    conflicts = (
        duplicate_records
        .groupby(measurement_key)[
            ["value", "unit", "project_city"]
        ]
        .nunique()
    )

    conflicting_keys = conflicts[
        (conflicts > 1).any(axis=1)
    ]

    if not conflicting_keys.empty:

        conflict_file = (
            OUTPUT_DIR / "conflicting_measurements.csv"
        )

        conflict_rows = duplicate_records.merge(
            conflicting_keys.reset_index()[measurement_key],
            on=measurement_key,
            how="inner"
        )

        conflict_rows.to_csv(
            conflict_file,
            index=False
        )

        raise ValueError(
            "Conflicting measurements detected. "
            f"Review {conflict_file}"
        )

before = len(df)

df = df.drop_duplicates(
    subset=measurement_key,
    keep="first"
).copy()

duplicate_keys_removed = before - len(df)

report.append({
    "operation": "Duplicate measurement keys removed",
    "count": duplicate_keys_removed
})

print(f"Duplicate measurement keys removed: {duplicate_keys_removed:,}")

# ============================================================
# STEP 9: OUTLIER DETECTION USING IQR
# ============================================================

print("\n" + "-" * 75)
print("OUTLIER DETECTION")
print("-" * 75)

df["outlier_flag"] = False
df["outlier_lower_bound"] = float("nan")
df["outlier_upper_bound"] = float("nan")

outlier_statistics = []

for pollutant in POLLUTANTS:

    mask = df["parameter_name"] == pollutant

    values = df.loc[mask, "value"]

    if values.empty:
        continue

    # Ensure measurements use consistent units
    units = df.loc[mask, "unit"].unique()

    if len(units) != 1:
        raise ValueError(
            f"Inconsistent units for {pollutant}: {units}"
        )

    q1 = values.quantile(0.25)
    q3 = values.quantile(0.75)

    iqr = q3 - q1

    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr

    outlier_mask = mask & (
        (df["value"] < lower_bound) |
        (df["value"] > upper_bound)
    )

    df.loc[mask, "outlier_lower_bound"] = lower_bound
    df.loc[mask, "outlier_upper_bound"] = upper_bound

    df.loc[outlier_mask, "outlier_flag"] = True

    count = int(outlier_mask.sum())

    percentage = count / len(values) * 100

    outlier_statistics.append({
        "pollutant": pollutant,
        "q1": q1,
        "q3": q3,
        "iqr": iqr,
        "lower_bound": lower_bound,
        "upper_bound": upper_bound,
        "outlier_count": count,
        "outlier_percentage": percentage
    })

    print(f"\nPollutant: {pollutant}")
    print(f"Q1: {q1:.2f}")
    print(f"Q3: {q3:.2f}")
    print(f"IQR: {iqr:.2f}")
    print(f"Lower bound: {lower_bound:.2f}")
    print(f"Upper bound: {upper_bound:.2f}")
    print(f"Potential outliers: {count:,}")
    print(f"Outlier percentage: {percentage:.2f}%")

total_outliers = int(df["outlier_flag"].sum())

report.append({
    "operation": "Potential outliers flagged and retained",
    "count": total_outliers
})

# ============================================================
# STEP 10: STANDARDIZE TIMEZONE AND EXTRACT DATE
# ============================================================

df["collected_at"] = (
    df["collected_at"]
    .dt.tz_convert("Asia/Kolkata")
)

df["date"] = df["collected_at"].dt.date

# ============================================================
# STEP 11: SORT DATASET
# ============================================================

df = df.sort_values(
    by=[
        "project_city",
        "station_id",
        "collected_at",
        "parameter_name"
    ]
).reset_index(drop=True)

# ============================================================
# STEP 12: FINAL QUALITY VALIDATION
# ============================================================

final_rows = len(df)

removed_rows = initial_rows - final_rows

retention_percentage = (
    final_rows / initial_rows * 100
    if initial_rows else 0
)

assert df[REQUIRED_COLUMNS].isna().sum().sum() == 0

assert (df["value"] >= 0).all()

assert not df.duplicated(
    subset=measurement_key
).any()

# ============================================================
# STEP 13: SAVE CLEANED DATASET
# ============================================================

df.to_csv(
    OUTPUT_FILE,
    index=False
)

report.extend([
    {
        "operation": "Initial records",
        "count": initial_rows
    },
    {
        "operation": "Total records removed",
        "count": removed_rows
    },
    {
        "operation": "Final records",
        "count": final_rows
    }
])

pd.DataFrame(report).to_csv(
    REPORT_FILE,
    index=False
)

# ============================================================
# STEP 14: GENERATE CLEANING SUMMARY
# ============================================================

summary_lines = [
    "=" * 75,
    "URBAN AIR QUALITY - DATA CLEANING SUMMARY",
    "=" * 75,
    "",
    f"Initial records: {initial_rows:,}",
    f"Final records: {final_rows:,}",
    f"Records removed: {removed_rows:,}",
    f"Data retention: {retention_percentage:.2f}%",
    "",
    f"Missing/invalid records removed: {invalid_removed:,}",
    f"Unwanted pollutants removed: {unwanted_removed:,}",
    f"Negative/non-finite readings removed: {negative_removed:,}",
    f"Exact duplicates removed: {exact_duplicates:,}",
    f"Duplicate measurement keys removed: {duplicate_keys_removed:,}",
    f"Potential outliers retained: {total_outliers:,}",
    "",
    "OUTLIER STATISTICS",
    "-" * 75
]

for stats in outlier_statistics:

    summary_lines.extend([
        f"\nPollutant: {stats['pollutant']}",
        f"Q1: {stats['q1']:.2f}",
        f"Q3: {stats['q3']:.2f}",
        f"IQR: {stats['iqr']:.2f}",
        f"Lower bound: {stats['lower_bound']:.2f}",
        f"Upper bound: {stats['upper_bound']:.2f}",
        f"Potential outliers: {stats['outlier_count']:,}",
        f"Percentage: {stats['outlier_percentage']:.2f}%"
    ])

summary_lines.extend([
    "",
    "CLEANING DECISIONS",
    "-" * 75,
    "1. No missing-value imputation performed.",
    "2. Potential outliers retained and flagged.",
    "3. Original raw dataset preserved.",
    "4. Timestamps standardized to Indian Standard Time.",
    "5. Daily date column created for aggregation.",
    "6. Final measurement keys validated.",
    "7. Pollutant units checked for consistency."
])

SUMMARY_FILE.write_text(
    "\n".join(summary_lines),
    encoding="utf-8"
)

# ============================================================
# FINAL OUTPUT
# ============================================================

print("\n" + "=" * 75)
print("DATA CLEANING COMPLETED")
print("=" * 75)

print(f"Initial records: {initial_rows:,}")
print(f"Final records: {final_rows:,}")
print(f"Records removed: {removed_rows:,}")
print(f"Data retention: {retention_percentage:.2f}%")
print(f"Potential outliers retained: {total_outliers:,}")

print("\nOutput files:")
print(f"1. {OUTPUT_FILE}")
print(f"2. {SUMMARY_FILE}")
print(f"3. {REPORT_FILE}")

print("\nNext stage: Data Integration")
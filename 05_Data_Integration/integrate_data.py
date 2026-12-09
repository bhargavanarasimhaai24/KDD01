
from pathlib import Path
import pandas as pd
import re

# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MEASUREMENT_FILE = (
    PROJECT_ROOT
    / "04_Data_Cleaning"
    / "cleaned_hourly_data.csv"
)

METADATA_FILE = (
    PROJECT_ROOT
    / "01_Data_Collection"
    / "station_metadata.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "05_Data_Integration"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "integrated_hourly_data.csv"
SUMMARY_FILE = OUTPUT_DIR / "integration_summary.txt"
REPORT_FILE = OUTPUT_DIR / "integration_report.csv"

EXPECTED_STATIONS = {
    "site_162": "Bengaluru",
    "site_1553": "Bengaluru",
    "site_1558": "Bengaluru",
    "site_199": "Hyderabad",
    "site_262": "Hyderabad",
    "site_251": "Hyderabad",
    "site_288": "Chennai",
    "site_306": "Chennai",
    "site_5363": "Chennai"
}

print("=" * 75)
print("URBAN AIR QUALITY - DATA INTEGRATION")
print("=" * 75)

# ============================================================
# STEP 1: LOAD DATASETS
# ============================================================

measurements = pd.read_csv(MEASUREMENT_FILE)
metadata = pd.read_csv(METADATA_FILE)

initial_rows = len(measurements)
initial_metadata_rows = len(metadata)

print(f"\nMeasurement records: {initial_rows:,}")
print(f"Available metadata records: {initial_metadata_rows:,}")

print("\nOriginal metadata columns:")
print(metadata.columns.tolist())

# ============================================================
# STEP 2: STANDARDIZE COLUMN NAMES
# ============================================================

def normalize_column(name):

    name = str(name).strip().lower()
    name = re.sub(r"[^a-z0-9]+", "_", name)

    return name.strip("_")


metadata.columns = [
    normalize_column(col)
    for col in metadata.columns
]

if metadata.columns.duplicated().any():
    raise ValueError(
        "Duplicate metadata column names after normalization."
    )


def find_column(candidates, required=False):

    for candidate in candidates:
        if candidate in metadata.columns:
            return candidate

    if required:
        raise ValueError(
            f"Required metadata column not found: {candidates}\n"
            f"Available columns: {metadata.columns.tolist()}"
        )

    return None


id_column = find_column(
    ["station_id", "site_id", "station_code", "id"],
    required=True
)

name_column = find_column([
    "station_name", "site_name",
    "station", "name", "location_name"
])

city_column = find_column([
    "project_city", "city", "city_name"
])

state_column = find_column([
    "state", "state_name"
])

latitude_column = find_column([
    "latitude", "lat", "coordinates_latitude"
])

longitude_column = find_column([
    "longitude", "lon", "lng", "coordinates_longitude"
])

# ============================================================
# STEP 3: STANDARDIZE STATION IDENTIFIERS
# ============================================================

def normalize_station_id(series):

    series = (
        series.astype("string")
        .str.strip()
        .str.lower()
    )

    # Convert numeric IDs to site_<number> format
    numeric_mask = series.str.fullmatch(
        r"\d+(?:\.0+)?",
        na=False
    )

    series.loc[numeric_mask] = (
        "site_" +
        series.loc[numeric_mask]
        .str.replace(r"\.0+$", "", regex=True)
    )

    return series


measurements["station_id"] = normalize_station_id(
    measurements["station_id"]
)

metadata["station_id"] = normalize_station_id(
    metadata[id_column]
)

# ============================================================
# STEP 4: SELECT PROJECT STATIONS
# ============================================================

selected_stations = set(EXPECTED_STATIONS.keys())

actual_stations = set(
    measurements["station_id"].dropna().unique()
)

if actual_stations != selected_stations:

    raise ValueError(
        f"Unexpected station selection.\n"
        f"Missing: {selected_stations - actual_stations}\n"
        f"Unexpected: {actual_stations - selected_stations}"
    )

metadata = metadata[
    metadata["station_id"].isin(selected_stations)
].copy()

print(f"\nSelected metadata records: {len(metadata)}")

# ============================================================
# STEP 5: SELECT RELEVANT METADATA ATTRIBUTES
# ============================================================

station_metadata = metadata[["station_id"]].copy()

optional_columns = {
    "station_name": name_column,
    "metadata_city": city_column,
    "state": state_column,
    "latitude": latitude_column,
    "longitude": longitude_column
}

for output_column, source_column in optional_columns.items():

    if source_column is not None:

        station_metadata[output_column] = (
            metadata[source_column]
        )

    else:

        print(
            f"Warning: {output_column} "
            "not available in metadata."
        )

if len(station_metadata.columns) == 1:
    raise ValueError(
        "No usable station attributes found."
    )

# Clean metadata text fields
for col in ["station_name", "metadata_city", "state"]:

    if col in station_metadata.columns:

        station_metadata[col] = (
            station_metadata[col]
            .astype("string")
            .str.strip()
            .replace("", pd.NA)
        )

# Validate geographical coordinates
for col, lower, upper in [
    ("latitude", -90, 90),
    ("longitude", -180, 180)
]:

    if col in station_metadata.columns:

        station_metadata[col] = pd.to_numeric(
            station_metadata[col],
            errors="coerce"
        )

        invalid = (
            station_metadata[col].notna()
            & ~station_metadata[col].between(lower, upper)
        )

        if invalid.any():
            raise ValueError(
                f"Invalid geographical coordinates: {col}"
            )

# ============================================================
# STEP 6: VALIDATE METADATA UNIQUENESS
# ============================================================

before = len(station_metadata)

station_metadata = (
    station_metadata.drop_duplicates().copy()
)

metadata_duplicates_removed = (
    before - len(station_metadata)
)

if station_metadata["station_id"].duplicated().any():

    conflicts = station_metadata[
        station_metadata["station_id"].duplicated(
            keep=False
        )
    ]

    conflicts.to_csv(
        OUTPUT_DIR / "conflicting_station_metadata.csv",
        index=False
    )

    raise ValueError(
        "Conflicting metadata found for station IDs."
    )

missing_stations = (
    selected_stations
    - set(station_metadata["station_id"])
)

if missing_stations:
    raise ValueError(
        f"Missing station metadata: {missing_stations}"
    )

print(f"Unique selected stations: {len(station_metadata)}")
print(f"Duplicate metadata rows removed: {metadata_duplicates_removed}")

# ============================================================
# STEP 7: PERFORM DATA INTEGRATION
# ============================================================

print("\n" + "-" * 75)
print("PERFORMING MANY-TO-ONE LEFT JOIN")
print("-" * 75)

integrated = measurements.merge(
    station_metadata,
    on="station_id",
    how="left",
    validate="many_to_one",
    indicator=True
)

matched_rows = int(
    (integrated["_merge"] == "both").sum()
)

unmatched_rows = int(
    (integrated["_merge"] == "left_only").sum()
)

print(f"Matched measurements: {matched_rows:,}")
print(f"Unmatched measurements: {unmatched_rows:,}")

if unmatched_rows > 0:

    integrated[
        integrated["_merge"] == "left_only"
    ].to_csv(
        OUTPUT_DIR / "unmatched_measurements.csv",
        index=False
    )

    raise ValueError(
        "Unmatched measurement records detected."
    )

integrated = integrated.drop(columns="_merge")

# ============================================================
# STEP 8: VALIDATE CITY CONSISTENCY
# ============================================================

def normalize_city(series):

    return (
        series.astype("string")
        .str.strip()
        .str.lower()
        .replace({"bangalore": "bengaluru"})
    )


expected_city = integrated["station_id"].map(
    EXPECTED_STATIONS
)

city_mismatch = (
    normalize_city(integrated["project_city"])
    != normalize_city(expected_city)
).fillna(True)

if city_mismatch.any():

    raise ValueError(
        "Measurement city does not match selected station."
    )

metadata_city_mismatches = 0

if "metadata_city" in integrated.columns:

    metadata_mismatch = (
        integrated["metadata_city"].notna()
        & (
            normalize_city(integrated["project_city"])
            != normalize_city(integrated["metadata_city"])
        )
    ).fillna(False)

    metadata_city_mismatches = int(
        metadata_mismatch.sum()
    )

    if metadata_city_mismatches > 0:

        integrated.loc[metadata_mismatch].to_csv(
            OUTPUT_DIR / "city_mismatches.csv",
            index=False
        )

        raise ValueError(
            "City mismatch between measurements and metadata."
        )

print("City consistency validation: PASSED")

# ============================================================
# STEP 9: FINAL VALIDATION
# ============================================================

final_rows = len(integrated)

if final_rows != initial_rows:
    raise ValueError(
        "Integration changed the measurement record count."
    )

measurement_key = [
    "station_id",
    "collected_at",
    "parameter_name"
]

duplicate_keys = int(
    integrated.duplicated(
        subset=measurement_key
    ).sum()
)

if duplicate_keys > 0:
    raise ValueError(
        "Duplicate measurement keys after integration."
    )

retention = (
    final_rows / initial_rows * 100
    if initial_rows else 0
)

# Count retained outliers
def count_outliers(data):

    return int(
        data["outlier_flag"]
        .astype(str)
        .str.strip()
        .str.lower()
        .eq("true")
        .sum()
    )


original_outliers = count_outliers(measurements)
retained_outliers = count_outliers(integrated)

if original_outliers != retained_outliers:
    raise ValueError(
        "Outlier count changed during integration."
    )

# ============================================================
# STEP 10: REORDER AND SORT DATASET
# ============================================================

preferred_columns = [
    "project_city",
    "state",
    "station_id",
    "station_name",
    "latitude",
    "longitude",
    "metadata_city",
    "date",
    "collected_at",
    "parameter_name",
    "unit",
    "value",
    "outlier_flag",
    "outlier_lower_bound",
    "outlier_upper_bound"
]

ordered_columns = [
    col for col in preferred_columns
    if col in integrated.columns
]

remaining_columns = [
    col for col in integrated.columns
    if col not in ordered_columns
]

integrated = integrated[
    ordered_columns + remaining_columns
]

integrated = integrated.sort_values([
    "project_city",
    "station_id",
    "collected_at",
    "parameter_name"
]).reset_index(drop=True)

# ============================================================
# STEP 11: GENERATE INTEGRATION REPORT
# ============================================================

report = (
    integrated
    .groupby(
        ["project_city", "station_id"],
        dropna=False
    )
    .agg(
        total_records=("value", "size"),
        pollutants=("parameter_name", "nunique"),
        first_date=("date", "min"),
        last_date=("date", "max")
    )
    .reset_index()
)

report = report.merge(
    station_metadata,
    on="station_id",
    how="left",
    validate="one_to_one"
)

report.to_csv(REPORT_FILE, index=False)

# ============================================================
# STEP 12: SAVE INTEGRATED DATASET
# ============================================================

integrated.to_csv(
    OUTPUT_FILE,
    index=False
)

# ============================================================
# STEP 13: GENERATE INTEGRATION SUMMARY
# ============================================================

summary_lines = [
    "=" * 75,
    "URBAN AIR QUALITY - DATA INTEGRATION SUMMARY",
    "=" * 75,
    "",
    f"Initial measurement records: {initial_rows:,}",
    f"Available metadata records: {initial_metadata_rows:,}",
    f"Selected stations: {len(station_metadata)}",
    f"Matched records: {matched_rows:,}",
    f"Unmatched records: {unmatched_rows:,}",
    f"Final integrated records: {final_rows:,}",
    f"Data retention: {retention:.2f}%",
    f"Duplicate measurement keys: {duplicate_keys}",
    f"Metadata city mismatches: {metadata_city_mismatches}",
    f"Potential outliers retained: {retained_outliers:,}",
    "",
    "METADATA COMPLETENESS",
    "-" * 75
]

for col in station_metadata.columns:

    missing = station_metadata[col].isna().sum()

    summary_lines.append(
        f"{col}: {missing} missing station values"
    )

summary_lines.extend([
    "",
    "CITY-WISE RECORD DISTRIBUTION",
    "-" * 75
])

city_counts = integrated["project_city"].value_counts()

for city, count in city_counts.items():

    summary_lines.append(
        f"{city}: {count:,} records"
    )

summary_lines.extend([
    "",
    "INTEGRATION METHOD",
    "-" * 75,
    "Join type: Left join",
    "Join key: station_id",
    "Relationship: Many-to-one",
    "Original measurement records preserved.",
    "Potential outliers preserved.",
    "",
    "FINAL DATASET COLUMNS",
    "-" * 75
])

summary_lines.extend(integrated.columns.tolist())

SUMMARY_FILE.write_text(
    "\n".join(summary_lines),
    encoding="utf-8"
)

# ============================================================
# FINAL OUTPUT
# ============================================================

print("\n" + "=" * 75)
print("DATA INTEGRATION COMPLETED")
print("=" * 75)

print(f"Initial records: {initial_rows:,}")
print(f"Final records: {final_rows:,}")
print(f"Matched records: {matched_rows:,}")
print(f"Unmatched records: {unmatched_rows:,}")
print(f"Data retention: {retention:.2f}%")
print(f"Total stations: {len(station_metadata)}")
print(f"Total cities: {integrated['project_city'].nunique()}")
print(f"Duplicate measurement keys: {duplicate_keys}")
print(f"Potential outliers retained: {retained_outliers:,}")

print("\nCity-wise distribution:")

for city, count in city_counts.items():
    print(f"{city}: {count:,}")

print("\nStation-wise integration report:")
print(report.to_string(index=False))

print("\nFinal dataset columns:")
print(integrated.columns.tolist())

print("\nOutput files:")
print(f"1. {OUTPUT_FILE}")
print(f"2. {SUMMARY_FILE}")
print(f"3. {REPORT_FILE}")

print("\nNext stage: Data Transformation")

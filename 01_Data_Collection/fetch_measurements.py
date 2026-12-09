
"""
fetch_measurements.py

Fetches hourly PM2.5, PM10, and NO2 measurements
for selected stations in Bengaluru, Hyderabad, and Chennai.

Period: 2023-01-01 to 2024-12-31

Input:
    selected_stations.csv

Outputs:
    02_Raw_Data/
        bengaluru_raw.csv
        hyderabad_raw.csv
        chennai_raw.csv
        all_cities_raw.csv
        download_log.csv
"""

import os
import sys
import time
from io import StringIO
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv


# ============================================================
# CONFIGURATION
# ============================================================

BASE_URL = "https://airquality.xkdr.org"

START_DATE = "2023-01-01"
END_DATE = "2024-12-31"

POLLUTANTS = ["PM2.5", "PM10", "NO2"]

INPUT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = INPUT_DIR.parent / "02_Raw_Data"

SELECTED_STATIONS_FILE = INPUT_DIR / "selected_stations.csv"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TIMEOUT = 90
MAX_RETRIES = 3
RETRY_DELAY = 5

# One month per request, per station.
DATE_RANGES = pd.date_range(
    start=START_DATE,
    end=END_DATE,
    freq="MS",
)


# ============================================================
# API SETUP
# ============================================================

def get_api_key():
    """Load API key from .env."""

    load_dotenv()

    api_key = os.getenv("AQI_API_KEY")

    if not api_key:
        raise ValueError(
            "AQI_API_KEY not found. "
            "Add it to your .env file."
        )

    return api_key


# ============================================================
# INPUT VALIDATION
# ============================================================

def load_selected_stations():
    """Load the station IDs selected after station inspection."""

    if not SELECTED_STATIONS_FILE.exists():
        raise FileNotFoundError(
            f"{SELECTED_STATIONS_FILE} not found.\n"
            "First run fetch_stations.py, inspect station_metadata.csv, "
            "and create selected_stations.csv."
        )

    stations_df = pd.read_csv(SELECTED_STATIONS_FILE)

    required_columns = ["station_id", "project_city"]

    missing_columns = [
        col for col in required_columns
        if col not in stations_df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns in selected_stations.csv: "
            f"{missing_columns}"
        )

    stations_df = stations_df.dropna(
        subset=["station_id", "project_city"]
    ).copy()

    stations_df["station_id"] = (
        stations_df["station_id"].astype(str).str.strip()
    )

    stations_df["project_city"] = (
        stations_df["project_city"].astype(str).str.strip()
    )

    stations_df = stations_df.drop_duplicates(
        subset=["station_id"]
    )

    if stations_df.empty:
        raise ValueError("No valid station IDs found.")

    return stations_df


# ============================================================
# API REQUEST
# ============================================================

def fetch_month(
    session,
    api_key,
    station_id,
    start_date,
    end_date,
):
    """Fetch one station's three pollutant readings for one month."""

    url = f"{BASE_URL}/v1/measurements"

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Accept": "text/csv",
    }

    params = [
        ("station", station_id),
        ("parameter", "PM2.5"),
        ("parameter", "PM10"),
        ("parameter", "NO2"),
        ("start", start_date),
        ("end", end_date),
        ("agg", "raw"),
        ("format", "csv"),
    ]

    for attempt in range(1, MAX_RETRIES + 1):

        try:
            response = session.get(
                url,
                headers=headers,
                params=params,
                timeout=TIMEOUT,
            )

            response.raise_for_status()

            if response.headers.get("X-Truncated", "").lower() == "true":
                raise RuntimeError(
                    f"API response was truncated for station "
                    f"{station_id}, {start_date} to {end_date}. "
                    "Use a smaller date range or a higher-tier key."
                )

            if not response.text.strip():
                return pd.DataFrame()

            # API returns CSV for format=csv.
            df = pd.read_csv(StringIO(response.text))

            return df

        except requests.exceptions.RequestException as error:

            print(
                f"    Request attempt {attempt}/{MAX_RETRIES} failed: "
                f"{error}"
            )

            if attempt == MAX_RETRIES:
                raise

            time.sleep(RETRY_DELAY * attempt)

    return pd.DataFrame()


# ============================================================
# DATE RANGE GENERATION
# ============================================================

def get_month_end(month_start):
    """Return the last calendar day of the given month."""

    next_month = month_start + pd.offsets.MonthBegin(1)

    return (next_month - pd.Timedelta(days=1)).strftime("%Y-%m-%d")


def get_month_ranges():
    """Generate monthly date ranges within the project period."""

    ranges = []

    for month_start in DATE_RANGES:

        month_end = pd.Timestamp(get_month_end(month_start))

        requested_start = pd.Timestamp(START_DATE)
        requested_end = pd.Timestamp(END_DATE)

        actual_start = max(month_start, requested_start)
        actual_end = min(month_end, requested_end)

        if actual_start <= actual_end:
            ranges.append(
                (
                    actual_start.strftime("%Y-%m-%d"),
                    actual_end.strftime("%Y-%m-%d"),
                )
            )

    return ranges


# ============================================================
# DATA PROCESSING
# ============================================================

def standardize_columns(df, station_id, city):
    """Add station and city metadata and standardize column names."""

    if df.empty:
        return df

    df.columns = [
        str(col).strip().lower()
        for col in df.columns
    ]

    # The API's raw measurement schema includes:
    # station_id, parameter_name, unit, collected_at, value.
    required = [
        "station_id",
        "parameter_name",
        "unit",
        "collected_at",
        "value",
    ]

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Unexpected API response schema. Missing: {missing}. "
            f"Received: {list(df.columns)}"
        )

    df["station_id"] = df["station_id"].fillna(station_id)
    df["project_city"] = city

    df["collected_at"] = pd.to_datetime(
        df["collected_at"],
        errors="coerce",
    )

    df["value"] = pd.to_numeric(
        df["value"],
        errors="coerce",
    )

    df["parameter_name"] = (
        df["parameter_name"].astype(str).str.strip()
    )

    df = df[
        df["parameter_name"].isin(POLLUTANTS)
    ].copy()

    return df


# ============================================================
# MAIN DOWNLOAD PROCESS
# ============================================================

def main():

    print("=" * 70)
    print("XKDR AIR QUALITY DATABASE - HOURLY MEASUREMENT COLLECTION")
    print("=" * 70)

    try:
        api_key = get_api_key()

        stations_df = load_selected_stations()
        month_ranges = get_month_ranges()

        print(f"\nSelected stations: {len(stations_df)}")
        print(f"Date range: {START_DATE} to {END_DATE}")
        print(f"Pollutants: {', '.join(POLLUTANTS)}")
        print(f"Monthly periods: {len(month_ranges)}")

        total_requests = len(stations_df) * len(month_ranges)

        print(f"Expected API requests: {total_requests}")

        session = requests.Session()

        city_data = {
            city: []
            for city in stations_df["project_city"].unique()
        }

        download_log = []

        completed = 0

        for _, station in stations_df.iterrows():

            station_id = station["station_id"]
            city = station["project_city"]

            print(f"\nStation: {station_id} | City: {city}")

            for start_date, end_date in month_ranges:

                completed += 1

                print(
                    f"  [{completed}/{total_requests}] "
                    f"{start_date} to {end_date}"
                )

                try:
                    df = fetch_month(
                        session=session,
                        api_key=api_key,
                        station_id=station_id,
                        start_date=start_date,
                        end_date=end_date,
                    )

                    df = standardize_columns(
                        df,
                        station_id,
                        city,
                    )

                    row_count = len(df)

                    if not df.empty:
                        city_data[city].append(df)

                    download_log.append({
                        "station_id": station_id,
                        "city": city,
                        "start_date": start_date,
                        "end_date": end_date,
                        "status": "success",
                        "records_downloaded": row_count,
                        "error": "",
                    })

                    print(f"    Records downloaded: {row_count}")

                except Exception as error:

                    print(f"    FAILED: {error}")

                    download_log.append({
                        "station_id": station_id,
                        "city": city,
                        "start_date": start_date,
                        "end_date": end_date,
                        "status": "failed",
                        "records_downloaded": 0,
                        "error": str(error),
                    })

        # ----------------------------------------------------
        # SAVE CITY-WISE RAW DATA
        # ----------------------------------------------------

        all_city_frames = []

        for city, frames in city_data.items():

            if frames:
                city_df = pd.concat(
                    frames,
                    ignore_index=True,
                )

                city_filename = (
                    city.lower().replace(" ", "_") + "_raw.csv"
                )

                city_path = OUTPUT_DIR / city_filename

                city_df.to_csv(
                    city_path,
                    index=False,
                    encoding="utf-8-sig",
                )

                all_city_frames.append(city_df)

                print(
                    f"\nSaved {city}: {len(city_df)} records"
                )

            else:
                print(f"\nNo records collected for {city}.")

        # ----------------------------------------------------
        # SAVE COMBINED DATASET
        # ----------------------------------------------------

        if all_city_frames:

            combined_df = pd.concat(
                all_city_frames,
                ignore_index=True,
            )

            combined_path = (
                OUTPUT_DIR / "all_cities_raw.csv"
            )

            combined_df.to_csv(
                combined_path,
                index=False,
                encoding="utf-8-sig",
            )

            print(
                f"\nCombined records: {len(combined_df)}"
            )

            print(f"Saved: {combined_path}")

        # ----------------------------------------------------
        # SAVE DOWNLOAD LOG
        # ----------------------------------------------------

        log_df = pd.DataFrame(download_log)

        log_path = OUTPUT_DIR / "download_log.csv"

        log_df.to_csv(
            log_path,
            index=False,
            encoding="utf-8-sig",
        )

        successful = (
            log_df["status"].eq("success").sum()
            if not log_df.empty else 0
        )

        failed = (
            log_df["status"].eq("failed").sum()
            if not log_df.empty else 0
        )

        print("\n" + "=" * 70)
        print("DOWNLOAD SUMMARY")
        print("=" * 70)

        print(f"Successful requests: {successful}")
        print(f"Failed requests: {failed}")
        print(f"Download log: {log_path}")

        if failed:
            print(
                "\nSome requests failed. Check download_log.csv "
                "before proceeding."
            )

        print("\nMeasurement collection process completed.")

        session.close()

    except Exception as error:
        print(f"\nError: {error}")
        sys.exit(1)


if __name__ == "__main__":
    main()

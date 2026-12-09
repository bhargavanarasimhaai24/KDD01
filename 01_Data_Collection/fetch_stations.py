
"""
fetch_stations.py

Fetches station metadata from the XKDR India Air Quality Database
and filters stations for Bengaluru, Hyderabad, and Chennai.

Outputs:
    01_Data_Collection/
        all_stations.csv
        station_metadata.csv
        stations_raw.json
"""

import json
import os
import sys
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv


# ============================================================
# CONFIGURATION
# ============================================================

BASE_URL = "https://airquality.xkdr.org"

CITIES = {
    "Bengaluru": ["bengaluru", "bangalore"],
    "Hyderabad": ["hyderabad"],
    "Chennai": ["chennai", "madras"],
}

OUTPUT_DIR = Path(__file__).resolve().parent
RAW_JSON_PATH = OUTPUT_DIR / "stations_raw.json"
ALL_STATIONS_PATH = OUTPUT_DIR / "all_stations.csv"
CITY_STATIONS_PATH = OUTPUT_DIR / "station_metadata.csv"

TIMEOUT = 60


# ============================================================
# API SETUP
# ============================================================

def get_api_key():
    """Load the API key from the project's .env file."""

    load_dotenv()

    api_key = os.getenv("AQI_API_KEY")

    if not api_key:
        raise ValueError(
            "AQI_API_KEY not found.\n"
            "Create a .env file and add:\n"
            "AQI_API_KEY=your_api_key_here"
        )

    return api_key


def make_request(endpoint, api_key):
    """Send an authenticated GET request to the API."""

    url = f"{BASE_URL}{endpoint}"

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Accept": "application/json",
    }

    response = requests.get(
        url,
        headers=headers,
        params={"format": "json"},
        timeout=TIMEOUT,
    )

    response.raise_for_status()

    return response.json()


# ============================================================
# RESPONSE HANDLING
# ============================================================

def extract_records(response_data):
    """
    Extract station records from the API response.

    Supports either a direct list or a dictionary containing
    a list under a common response key.
    """

    if isinstance(response_data, list):
        return response_data

    if isinstance(response_data, dict):

        possible_keys = [
            "stations",
            "data",
            "results",
            "items",
        ]

        for key in possible_keys:
            value = response_data.get(key)

            if isinstance(value, list):
                return value

        # Some APIs return records under a nested result object.
        for value in response_data.values():
            if isinstance(value, dict):
                for key in possible_keys:
                    nested_value = value.get(key)

                    if isinstance(nested_value, list):
                        return nested_value

    raise ValueError(
        "Could not identify the station records in the API response. "
        "Inspect stations_raw.json to check the response structure."
    )


# ============================================================
# STATION FILTERING
# ============================================================

def identify_city(city_value):
    """Map API city names to our project's standard city names."""

    if pd.isna(city_value):
        return None

    city_value = str(city_value).strip().lower()

    for standard_city, aliases in CITIES.items():
        if city_value in aliases:
            return standard_city

    return None


def filter_target_cities(stations_df):
    """Keep stations belonging to the three target cities."""

    # API documentation uses city_name for station metadata.
    # The fallback names make the script more tolerant of
    # minor schema variations.
    city_column = None

    for column in ["city_name", "city", "station_city"]:
        if column in stations_df.columns:
            city_column = column
            break

    if city_column is None:
        raise ValueError(
            "City column not found in station metadata. "
            f"Available columns: {list(stations_df.columns)}"
        )

    stations_df["project_city"] = (
        stations_df[city_column].apply(identify_city)
    )

    filtered_df = stations_df[
        stations_df["project_city"].notna()
    ].copy()

    return filtered_df


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 65)
    print("XKDR AIR QUALITY DATABASE - STATION COLLECTION")
    print("=" * 65)

    try:
        api_key = get_api_key()

        print("\nFetching station metadata...")

        response_data = make_request("/v1/stations", api_key)

        # Preserve the original API response.
        with open(RAW_JSON_PATH, "w", encoding="utf-8") as file:
            json.dump(
                response_data,
                file,
                indent=4,
                ensure_ascii=False,
            )

        records = extract_records(response_data)

        if not records:
            raise ValueError("The API returned no station records.")

        stations_df = pd.DataFrame(records)

        print(f"Total stations retrieved: {len(stations_df)}")

        # Save all stations before filtering.
        stations_df.to_csv(
            ALL_STATIONS_PATH,
            index=False,
            encoding="utf-8-sig",
        )

        # Filter the three target cities.
        target_df = filter_target_cities(stations_df)

        if target_df.empty:
            raise ValueError(
                "No stations matched the target cities. "
                "Inspect all_stations.csv and check the city names."
            )

        # Remove duplicate station records.
        if "station_id" in target_df.columns:
            target_df = target_df.drop_duplicates(
                subset=["station_id"]
            )

        target_df = target_df.sort_values(
            by=["project_city", "station_name"],
            na_position="last",
        )

        target_df.to_csv(
            CITY_STATIONS_PATH,
            index=False,
            encoding="utf-8-sig",
        )

        print("\nStation collection completed.")
        print("-" * 65)

        print("\nStations available by city:")

        city_counts = target_df.groupby("project_city").size()

        for city in CITIES:
            count = int(city_counts.get(city, 0))
            print(f"{city}: {count} stations")

        print("\nOutput files:")
        print(f"1. {ALL_STATIONS_PATH}")
        print(f"2. {CITY_STATIONS_PATH}")
        print(f"3. {RAW_JSON_PATH}")

        print("\nNext step:")
        print(
            "Inspect station_metadata.csv and select "
            "2-3 suitable stations per city."
        )

    except requests.exceptions.HTTPError as error:
        print(f"\nAPI HTTP error: {error}")

        if error.response is not None:
            print(error.response.text[:1000])

        sys.exit(1)

    except requests.exceptions.RequestException as error:
        print(f"\nNetwork/API connection error: {error}")
        sys.exit(1)

    except Exception as error:
        print(f"\nError: {error}")
        sys.exit(1)


if __name__ == "__main__":
    main()

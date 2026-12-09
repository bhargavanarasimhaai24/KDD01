# Urban Air Quality - Final Dataset

## Project

Urban Air Quality Pattern Discovery and Pollution Risk
Analysis Using Data Mining.

## Data Source

XKDR India Air Quality Database
https://airquality.xkdr.org

## Dataset Scope

- Cities: Bengaluru, Hyderabad and Chennai
- Monitoring stations: 9
- Study period: 2023-01-01 to 2024-12-31
- Study duration: 731 days
- Pollutants: PM2.5, PM10 and NO2
- Granularity: Daily, per monitoring station
- Timestamp status: Verified

## Available Files

| File | Records | Columns |
|---|---:|---:|
| air_quality_daily.csv | 5251 | 26 |
| air_quality_complete_calendar.csv | 6579 | 44 |
| station_dimension.csv | 9 | 6 |
| data_dictionary.csv | 44 | 11 |

The dataset_summary.txt file contains detailed statistics
and validation results.

## Main Mining Dataset

air_quality_daily.csv contains daily station records where
all three pollutants have at least 18 observed hours.

- Missing values: 0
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

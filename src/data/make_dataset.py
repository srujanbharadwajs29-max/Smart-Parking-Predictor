"""
make_dataset.py
================
Data Ingestion & Cleaning Pipeline for the Smart Parking Availability &
Time-Series Prediction system.

Reads raw parking usage data from `data/raw/`, validates schema, cleans and
sanitizes it, computes the base target column (`occupancy_rate_percent`),
downcasts dtypes to reduce memory footprint, and writes the result to
`data/processed/parking_cleaned.parquet`.

Usage
-----
    python -m src.data.make_dataset
    # or, from the project root:
    python src/data/make_dataset.py

    # optional CLI overrides
    python src/data/make_dataset.py --input data/raw/parking.csv \
                                     --output data/processed/parking_cleaned.parquet
"""

from __future__ import annotations

import argparse
import glob
import logging
import sys
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# Paths & constants
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
DEFAULT_OUTPUT = PROCESSED_DIR / "parking_cleaned.parquet"

REQUIRED_COLUMNS = [
    "parking_id",
    "zone",
    "date_time",
    "total_slots",
    "occupied_slots",
    "entry_count",
    "exit_count",
    "parking_fee_collected",
    "violation_reported",
]

# Columns treated as low-cardinality categoricals.
CATEGORICAL_COLUMNS = ["parking_id", "zone", "violation_reported"]

# Occupancy-related numeric columns that get time-series style imputation
# (interpolation + forward/backward fill) rather than a static statistic.
TIME_SERIES_IMPUTE_COLUMNS = [
    "total_slots",
    "occupied_slots",
    "entry_count",
    "exit_count",
]

NUMERIC_MEDIAN_IMPUTE_COLUMNS = ["parking_fee_collected"]

# --------------------------------------------------------------------------- #
# Logging
# --------------------------------------------------------------------------- #
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("make_dataset")


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _memory_usage_mb(df: pd.DataFrame) -> float:
    """Return the deep memory usage of a DataFrame in megabytes."""
    return df.memory_usage(deep=True).sum() / (1024 ** 2)


def discover_raw_files(raw_dir: Path) -> list[Path]:
    """Find candidate raw data files (csv/parquet) inside `raw_dir`."""
    patterns: Iterable[str] = ("*.csv", "*.parquet", "*.pq")
    files: list[Path] = []
    for pattern in patterns:
        files.extend(sorted(raw_dir.glob(pattern)))
    return files


def load_raw_data(input_path: Path | None, raw_dir: Path) -> pd.DataFrame:
    """
    Load raw parking data into a single DataFrame.

    If `input_path` is given, load that single file. Otherwise, discover and
    concatenate every csv/parquet file found in `raw_dir`.
    """
    if input_path is not None:
        files = [input_path]
    else:
        files = discover_raw_files(raw_dir)

    if not files:
        raise FileNotFoundError(
            f"No raw data files found. Expected .csv/.parquet files in '{raw_dir}'. "
            "Place the Kaggle 'smart-parking-usage-and-occupancy-analytics' export there."
        )

    logger.info("Discovered %d raw file(s): %s", len(files), [f.name for f in files])

    frames = []
    for f in files:
        logger.info("Reading raw file: %s", f)
        if f.suffix.lower() == ".csv":
            df_part = pd.read_csv(f)
        elif f.suffix.lower() in (".parquet", ".pq"):
            df_part = pd.read_parquet(f)
        else:
            logger.warning("Skipping unsupported file type: %s", f)
            continue
        frames.append(df_part)

    df = pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]
    return df


def validate_schema(df: pd.DataFrame) -> None:
    """Ensure all required columns are present; raise a clear error otherwise."""
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"Raw dataset is missing required column(s): {missing}. "
            f"Found columns: {list(df.columns)}"
        )
    logger.info("Schema validation passed. All %d required columns present.",
                len(REQUIRED_COLUMNS))


def parse_datetime(df: pd.DataFrame) -> pd.DataFrame:
    """Parse `date_time` into a proper datetime dtype and sort chronologically."""
    df["date_time"] = pd.to_datetime(df["date_time"], errors="coerce")
    n_bad = df["date_time"].isna().sum()
    if n_bad:
        logger.warning("Dropping %d row(s) with unparseable date_time values.", n_bad)
        df = df.dropna(subset=["date_time"])

    sort_cols = ["parking_id", "date_time"] if "parking_id" in df.columns else ["date_time"]
    df = df.sort_values(sort_cols).reset_index(drop=True)
    return df


def downcast_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Downcast numeric dtypes and cast low-cardinality strings to category."""
    int_cols = df.select_dtypes(include=["int64"]).columns
    for col in int_cols:
        df[col] = pd.to_numeric(df[col], downcast="integer")

    float_cols = df.select_dtypes(include=["float64"]).columns
    for col in float_cols:
        df[col] = pd.to_numeric(df[col], downcast="float")

    for col in CATEGORICAL_COLUMNS:
        if col in df.columns:
            df[col] = df[col].astype("category")

    return df


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    before = len(df)
    df = df.drop_duplicates()
    removed = before - len(df)
    if removed:
        logger.info("Removed %d duplicate row(s).", removed)
    return df


def impute_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Time-series interpolation / forward-fill for occupancy-related metrics,
    median for continuous numeric columns, and mode for categoricals.
    """
    missing_before = df.isna().sum()
    missing_before = missing_before[missing_before > 0]
    if not missing_before.empty:
        logger.info("Missing values before imputation:\n%s", missing_before.to_string())
    else:
        logger.info("No missing values detected before imputation.")

    group_col = "parking_id" if "parking_id" in df.columns else None

    # --- Time-series style imputation for occupancy metrics ---
    for col in TIME_SERIES_IMPUTE_COLUMNS:
        if col not in df.columns:
            continue
        if group_col:
            df[col] = (
                df.groupby(group_col, observed=True)[col]
                .apply(lambda s: s.interpolate(method="linear", limit_direction="both"))
                .reset_index(level=0, drop=True)
            )
        else:
            df[col] = df[col].interpolate(method="linear", limit_direction="both")
        # Fallback for any values interpolation couldn't reach (e.g. whole group NaN)
        df[col] = df[col].ffill().bfill()

    # --- Median imputation for remaining continuous numeric columns ---
    for col in NUMERIC_MEDIAN_IMPUTE_COLUMNS:
        if col in df.columns and df[col].isna().any():
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)

    # --- Mode imputation for categorical / low-cardinality columns ---
    for col in CATEGORICAL_COLUMNS:
        if col in df.columns and df[col].isna().any():
            mode_val = df[col].mode(dropna=True)
            fill_val = mode_val.iloc[0] if not mode_val.empty else "unknown"
            if fill_val not in df[col].cat.categories:
                df[col] = df[col].cat.add_categories([fill_val])
            df[col] = df[col].fillna(fill_val)

    missing_after = df.isna().sum().sum()
    logger.info("Total remaining missing values after imputation: %d", missing_after)
    return df


def handle_zero_slot_division(df: pd.DataFrame) -> pd.DataFrame:
    """
    Guard against division-by-zero for any total_slots == 0 rows.
    Such rows cannot yield a meaningful occupancy rate, so total_slots is
    treated as NaN for the calculation and the resulting rate is set to 0.
    """
    zero_slot_mask = df["total_slots"] <= 0
    n_zero = int(zero_slot_mask.sum())
    if n_zero:
        logger.warning(
            "Found %d row(s) with total_slots <= 0. "
            "occupancy_rate_percent will be set to 0 for these rows.", n_zero
        )
    return df, zero_slot_mask


def compute_occupancy_rate(df: pd.DataFrame) -> pd.DataFrame:
    """Compute occupancy_rate_percent = (occupied_slots / total_slots) * 100."""
    df, zero_slot_mask = handle_zero_slot_division(df)

    safe_total = df["total_slots"].where(~zero_slot_mask, other=np.nan)
    occupancy_rate = (df["occupied_slots"] / safe_total) * 100.0
    occupancy_rate = occupancy_rate.fillna(0.0)

    # Occupancy can't logically exceed 100% or fall below 0%; clip defensively
    # (data entry errors, e.g. occupied_slots > total_slots).
    n_clipped = int(((occupancy_rate < 0) | (occupancy_rate > 100)).sum())
    if n_clipped:
        logger.warning(
            "Clipping %d occupancy_rate_percent value(s) outside the [0, 100] range.",
            n_clipped,
        )
    df["occupancy_rate_percent"] = occupancy_rate.clip(lower=0, upper=100).astype("float32")
    return df


def handle_outliers_iqr(df: pd.DataFrame, column: str = "occupancy_rate_percent") -> pd.DataFrame:
    """
    Detect extreme outliers in `column` using the IQR method and cap them
    (winsorize) at the computed bounds rather than dropping rows, to preserve
    time-series continuity for downstream forecasting.
    """
    q1 = df[column].quantile(0.25)
    q3 = df[column].quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr

    outlier_mask = (df[column] < lower_bound) | (df[column] > upper_bound)
    n_outliers = int(outlier_mask.sum())

    if n_outliers:
        logger.info(
            "Detected %d outlier(s) in '%s' using IQR bounds [%.2f, %.2f]. Capping values.",
            n_outliers, column, lower_bound, upper_bound,
        )
        df[column] = df[column].clip(lower=max(lower_bound, 0), upper=min(upper_bound, 100))
    else:
        logger.info("No IQR outliers detected in '%s'.", column)

    return df


def run_pipeline(input_path: Path | None = None, output_path: Path = DEFAULT_OUTPUT) -> pd.DataFrame:
    """Execute the full ingestion & cleaning pipeline end to end."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 70)
    logger.info("Starting Smart Parking data ingestion & cleaning pipeline")
    logger.info("=" * 70)

    # 1. Load & validate
    df = load_raw_data(input_path, RAW_DIR)
    dims_before = df.shape
    mem_before = _memory_usage_mb(df)
    logger.info("Raw data shape: %s | Memory footprint: %.2f MB", dims_before, mem_before)

    validate_schema(df)
    # Map parking_id to zone so that we have distinct parking lot series (Mall, Hospital, etc.)
    # instead of a unique ID per row which prevents lag/rolling feature computation.
    df["parking_id"] = df["zone"]
    df = parse_datetime(df)

    # 2. Clean & sanitize
    df = remove_duplicates(df)
    df = impute_missing_values(df)
    df = compute_occupancy_rate(df)
    df = handle_outliers_iqr(df, column="occupancy_rate_percent")

    # 3. Optimize memory footprint
    df = downcast_dtypes(df)

    dims_after = df.shape
    mem_after = _memory_usage_mb(df)
    reduction_pct = (1 - mem_after / mem_before) * 100 if mem_before else 0.0

    logger.info("-" * 70)
    logger.info("Pipeline summary")
    logger.info("-" * 70)
    logger.info("Shape before -> after : %s -> %s", dims_before, dims_after)
    logger.info("Memory before         : %.2f MB", mem_before)
    logger.info("Memory after          : %.2f MB", mem_after)
    logger.info("Memory reduction      : %.1f%%", reduction_pct)

    # 4. Persist output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False, engine="pyarrow")
    logger.info("Clean dataset written to: %s", output_path)
    logger.info("=" * 70)
    logger.info("Pipeline completed successfully.")
    logger.info("=" * 70)

    return df


# --------------------------------------------------------------------------- #
# CLI entry point
# --------------------------------------------------------------------------- #
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Smart Parking data ingestion & cleaning pipeline."
    )
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Path to a specific raw file. If omitted, all csv/parquet files "
             "in data/raw/ are loaded and concatenated.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(DEFAULT_OUTPUT),
        help="Path to write the cleaned parquet output.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = Path(args.input) if args.input else None
    output_path = Path(args.output)

    try:
        run_pipeline(input_path=input_path, output_path=output_path)
    except Exception:
        logger.exception("Pipeline failed.")
        sys.exit(1)


if __name__ == "__main__":
    main()
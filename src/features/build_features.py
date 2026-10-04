"""
build_features.py
==================
Scikit-Learn style, object-oriented feature engineering pipeline for the
Smart Parking Predictor. Transforms cleaned time-series data (output of
`src/data/make_dataset.py`) into a leakage-safe, high-predictive feature set.

The core class, `FeatureEngineer`, follows the familiar
`fit()` / `transform()` / `fit_transform()` contract so it can be dropped
into a Scikit-Learn `Pipeline` alongside downstream estimators.

CRITICAL LEAKAGE SAFEGUARD
--------------------------
All lag and rolling-window features are computed strictly per `parking_id`,
after sorting by `['parking_id', 'date_time']`, and are built from a
`shift(1)`-ed series. This guarantees that, for any given row, only
information strictly *before* that timestamp is used — the current row's
own `occupancy_rate_percent` never leaks into its own features.

Usage
-----
    from src.features.build_features import FeatureEngineer

    fe = FeatureEngineer()
    features_df = fe.fit_transform(df)
    fe.save_metadata()  # writes src/features/feature_metadata.json
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("build_features")

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parents[2]
FEATURES_DIR = PROJECT_ROOT / "src" / "features"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

DEFAULT_METADATA_PATH = FEATURES_DIR / "feature_metadata.json"
DEFAULT_OUTPUT_PATH = PROCESSED_DIR / "parking_features.parquet"

# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
LAG_HOURS = [1, 2, 24, 168]
ROLLING_3H = 3
ROLLING_24H = 24
EMA_SPANS = {"ema_6h": 6, "ema_24h": 24}

REQUIRED_INPUT_COLUMNS = [
    "parking_id",
    "date_time",
    "total_slots",
    "occupied_slots",
    "entry_count",
    "exit_count",
    "parking_fee_collected",
    "occupancy_rate_percent",
]


@dataclass
class FeatureEngineer:
    """
    Leakage-safe feature engineering transformer for parking time-series data.

    Parameters
    ----------
    id_col : str
        Column identifying each unique parking location/sensor.
    datetime_col : str
        Timestamp column.
    target_col : str
        The occupancy metric that lags/rolling stats are derived from.
    lag_hours : list[int]
        Hour offsets to generate lag features for.

    Attributes (populated after fit)
    ---------------------------------
    feature_metadata_ : dict
        Mapping describing every engineered feature (name, category,
        formula/description, source columns).
    nan_report_ : pd.DataFrame | None
        Report of NaNs introduced by lag/rolling features, populated after
        `transform()` runs `report_and_handle_nans()`.
    """

    id_col: str = "parking_id"
    datetime_col: str = "date_time"
    target_col: str = "occupancy_rate_percent"
    lag_hours: list[int] = field(default_factory=lambda: list(LAG_HOURS))

    is_fitted_: bool = field(default=False, init=False)
    feature_metadata_: dict = field(default_factory=dict, init=False)
    nan_report_: pd.DataFrame | None = field(default=None, init=False)

    # ----------------------------------------------------------------- #
    # Scikit-Learn style API
    # ----------------------------------------------------------------- #
    def fit(self, df: pd.DataFrame, y=None) -> "FeatureEngineer":
        """
        Validate schema and prepare internal metadata. No statistics are
        learned from the data itself (all transforms are row/group-wise),
        so `fit` mainly performs validation and metadata bookkeeping —
        kept as a separate step to match the Scikit-Learn transformer API
        and to allow future stateful extensions (e.g. learned encodings).
        """
        self._validate_input(df)
        self.feature_metadata_ = self._build_feature_metadata()
        self.is_fitted_ = True
        logger.info(
            "FeatureEngineer fitted. %d feature definitions registered.",
            len(self.feature_metadata_),
        )
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply the full leakage-safe feature engineering pipeline and return
        a new DataFrame (input is not mutated).
        """
        if not self.is_fitted_:
            raise RuntimeError("FeatureEngineer.fit() must be called before transform().")

        self._validate_input(df)

        out = df.copy()

        # CRITICAL: sort before any per-group temporal computation.
        out = out.sort_values([self.id_col, self.datetime_col]).reset_index(drop=True)

        out = self._add_temporal_features(out)
        out = self._add_cyclical_features(out)
        out = self._add_business_flags(out)
        out = self._add_ratio_flow_features(out)
        out = self._add_lag_and_rolling_features(out)

        self.nan_report_ = self.report_and_handle_nans(out, strategy="report_only")

        logger.info(
            "Feature transform complete. Shape: %s | Total columns: %d",
            out.shape, out.shape[1],
        )
        return out

    def fit_transform(self, df: pd.DataFrame, y=None) -> pd.DataFrame:
        return self.fit(df, y).transform(df)

    # ----------------------------------------------------------------- #
    # 1. Temporal & business window features
    # ----------------------------------------------------------------- #
    def _add_temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        dt = pd.to_datetime(df[self.datetime_col])
        df["hour"] = dt.dt.hour.astype("int16")
        df["day_of_week"] = dt.dt.dayofweek.astype("int16")  # 0=Mon ... 6=Sun
        df["day_of_month"] = dt.dt.day.astype("int16")
        df["month"] = dt.dt.month.astype("int16")
        df["quarter"] = dt.dt.quarter.astype("int16")
        df["is_weekend"] = (df["day_of_week"] >= 5).astype("int8")
        df["is_month_start"] = dt.dt.is_month_start.astype("int8")
        df["is_month_end"] = dt.dt.is_month_end.astype("int8")
        return df

    def _add_cyclical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24).astype("float32")
        df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24).astype("float32")

        df["day_of_week_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7).astype("float32")
        df["day_of_week_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7).astype("float32")

        df["month_sin"] = np.sin(2 * np.pi * (df["month"] - 1) / 12).astype("float32")
        df["month_cos"] = np.cos(2 * np.pi * (df["month"] - 1) / 12).astype("float32")
        return df

    def _add_business_flags(self, df: pd.DataFrame) -> pd.DataFrame:
        hour = df["hour"]
        df["is_rush_hour"] = (
            hour.between(8, 10, inclusive="left") | hour.between(17, 19, inclusive="left")
        ).astype("int8")
        df["is_morning"] = hour.between(5, 12, inclusive="left").astype("int8")
        df["is_evening"] = hour.between(17, 21, inclusive="left").astype("int8")
        df["is_business_hour"] = hour.between(9, 17, inclusive="left").astype("int8")
        return df

    # ----------------------------------------------------------------- #
    # 2. Ratios & flow metrics
    # ----------------------------------------------------------------- #
    def _add_ratio_flow_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df["available_slots"] = (df["total_slots"] - df["occupied_slots"]).astype("float32")
        df["net_flow"] = (df["entry_count"] - df["exit_count"]).astype("float32")

        safe_total_slots = df["total_slots"].replace(0, np.nan)
        df["turnover_ratio"] = (
            (df["entry_count"] + df["exit_count"]) / safe_total_slots
        ).fillna(0.0).astype("float32")

        df["revenue_per_entry"] = (
            df["parking_fee_collected"] / (df["entry_count"] + 1)
        ).astype("float32")
        return df

    # ----------------------------------------------------------------- #
    # 3. Leakage-safe lags & rolling statistics
    # ----------------------------------------------------------------- #
    def _add_lag_and_rolling_features(self, df: pd.DataFrame) -> pd.DataFrame:
        # NOTE: df must already be sorted by [id_col, datetime_col] (done in transform()).
        grouped_target = df.groupby(self.id_col, observed=True)[self.target_col]

        # --- Lags ---
        lag_name_map = {1: "lag_1h_occupancy", 2: "lag_2h_occupancy",
                         24: "lag_24h_occupancy", 168: "lag_168h_occupancy"}
        for h in self.lag_hours:
            col_name = lag_name_map.get(h, f"lag_{h}h_occupancy")
            df[col_name] = grouped_target.shift(h).astype("float32")

        # --- Rolling windows: ALWAYS built on the shift(1) series so the
        #     current row's own value can never enter its own window. ---
        shifted = grouped_target.shift(1)
        shifted_grouped = shifted.groupby(df[self.id_col], observed=True)

        df["rolling_mean_3h"] = shifted_grouped.transform(
            lambda s: s.rolling(window=ROLLING_3H, min_periods=1).mean()
        ).astype("float32")
        df["rolling_std_3h"] = shifted_grouped.transform(
            lambda s: s.rolling(window=ROLLING_3H, min_periods=1).std()
        ).astype("float32")

        df["rolling_mean_24h"] = shifted_grouped.transform(
            lambda s: s.rolling(window=ROLLING_24H, min_periods=1).mean()
        ).astype("float32")
        df["rolling_max_24h"] = shifted_grouped.transform(
            lambda s: s.rolling(window=ROLLING_24H, min_periods=1).max()
        ).astype("float32")
        df["rolling_min_24h"] = shifted_grouped.transform(
            lambda s: s.rolling(window=ROLLING_24H, min_periods=1).min()
        ).astype("float32")
        df["rolling_range_24h"] = (df["rolling_max_24h"] - df["rolling_min_24h"]).astype("float32")

        # --- Exponential moving averages (also on the shifted series) ---
        for name, span in EMA_SPANS.items():
            df[name] = shifted_grouped.transform(
                lambda s, span=span: s.ewm(span=span, min_periods=1, adjust=False).mean()
            ).astype("float32")

        return df

    # ----------------------------------------------------------------- #
    # 4. Output & hygiene
    # ----------------------------------------------------------------- #
    def report_and_handle_nans(
        self, df: pd.DataFrame, strategy: str = "report_only"
    ) -> pd.DataFrame:
        """
        Report NaNs introduced by lag/rolling calculations (expected at the
        start of each parking_id's history) and optionally handle them.

        Parameters
        ----------
        df : pd.DataFrame
        strategy : {"report_only", "drop", "fill_zero", "fill_backward"}
            - "report_only": just log/return the report, leave df untouched.
            - "drop": rows with any NaN in the lag/rolling feature set would
              need to be dropped by the caller using the returned mask info.
            - "fill_zero": not applied in-place here; see `handle_nans()`.
            - "fill_backward": not applied in-place here; see `handle_nans()`.

        Returns
        -------
        pd.DataFrame
            Summary table: column, missing_count, missing_percent.
        """
        lag_roll_cols = [c for c in df.columns if c.startswith(("lag_", "rolling_", "ema_"))]
        missing_count = df[lag_roll_cols].isna().sum()
        missing_percent = (missing_count / len(df) * 100).round(2) if len(df) else missing_count

        report = pd.DataFrame(
            {
                "column": lag_roll_cols,
                "missing_count": missing_count.values,
                "missing_percent": missing_percent.values,
            }
        ).sort_values("missing_percent", ascending=False).reset_index(drop=True)

        total_missing = int(missing_count.sum())
        logger.info(
            "Lag/rolling NaN report (strategy='%s'): %d total missing cells across %d columns.",
            strategy, total_missing, len(lag_roll_cols),
        )
        if total_missing:
            logger.info("\n%s", report.to_string(index=False))

        return report

    def handle_nans(
        self, df: pd.DataFrame, strategy: str = "drop"
    ) -> pd.DataFrame:
        """
        Actually resolve NaNs produced by lag/rolling features.

        strategy:
            - "drop": drop rows containing any NaN in a lag/rolling/EMA column
              (typically the first `max(lag_hours)` hours per parking_id).
            - "fill_zero": fill remaining NaNs with 0.
            - "fill_backward": group-wise backward fill (uses the earliest
              available value within the same parking_id).
        """
        lag_roll_cols = [c for c in df.columns if c.startswith(("lag_", "rolling_", "ema_"))]
        before = len(df)

        if strategy == "drop":
            df = df.dropna(subset=lag_roll_cols)
        elif strategy == "fill_zero":
            df[lag_roll_cols] = df[lag_roll_cols].fillna(0)
        elif strategy == "fill_backward":
            df[lag_roll_cols] = (
                df.groupby(self.id_col, observed=True)[lag_roll_cols]
                .transform(lambda g: g.bfill())
            )
        else:
            raise ValueError(f"Unknown NaN-handling strategy: '{strategy}'")

        after = len(df)
        logger.info(
            "handle_nans(strategy='%s'): rows %d -> %d (%d affected).",
            strategy, before, after, before - after,
        )
        return df.reset_index(drop=True)

    # ----------------------------------------------------------------- #
    # Metadata & persistence
    # ----------------------------------------------------------------- #
    def _build_feature_metadata(self) -> dict:
        metadata = {
            "temporal": {
                "hour": "Hour of day (0-23) extracted from date_time.",
                "day_of_week": "Day of week (0=Mon .. 6=Sun).",
                "day_of_month": "Calendar day of month (1-31).",
                "month": "Calendar month (1-12).",
                "quarter": "Calendar quarter (1-4).",
                "is_weekend": "1 if Saturday/Sunday else 0.",
                "is_month_start": "1 if first calendar day of month else 0.",
                "is_month_end": "1 if last calendar day of month else 0.",
            },
            "cyclical": {
                "hour_sin": "sin(2*pi*hour/24)",
                "hour_cos": "cos(2*pi*hour/24)",
                "day_of_week_sin": "sin(2*pi*day_of_week/7)",
                "day_of_week_cos": "cos(2*pi*day_of_week/7)",
                "month_sin": "sin(2*pi*(month-1)/12)",
                "month_cos": "cos(2*pi*(month-1)/12)",
            },
            "business_flags": {
                "is_rush_hour": "1 if hour in [8,10) or [17,19) else 0.",
                "is_morning": "1 if hour in [5,12) else 0.",
                "is_evening": "1 if hour in [17,21) else 0.",
                "is_business_hour": "1 if hour in [9,17) else 0.",
            },
            "ratios_flow": {
                "available_slots": "total_slots - occupied_slots",
                "net_flow": "entry_count - exit_count",
                "turnover_ratio": "(entry_count + exit_count) / total_slots (0 when total_slots == 0)",
                "revenue_per_entry": "parking_fee_collected / (entry_count + 1)",
            },
            "lags": {
                f"lag_{h}h_occupancy": (
                    f"{self.target_col} shifted {h} hour(s) back, computed per {self.id_col} "
                    f"after sorting by [{self.id_col}, {self.datetime_col}]."
                )
                for h in self.lag_hours
            },
            "rolling": {
                "rolling_mean_3h": "3h rolling mean of shift(1) occupancy (leakage-safe).",
                "rolling_std_3h": "3h rolling std of shift(1) occupancy (leakage-safe).",
                "rolling_mean_24h": "24h rolling mean of shift(1) occupancy (leakage-safe).",
                "rolling_max_24h": "24h rolling max of shift(1) occupancy (leakage-safe).",
                "rolling_min_24h": "24h rolling min of shift(1) occupancy (leakage-safe).",
                "rolling_range_24h": "rolling_max_24h - rolling_min_24h.",
                "ema_6h": "Exponentially weighted mean (span=6) of shift(1) occupancy.",
                "ema_24h": "Exponentially weighted mean (span=24) of shift(1) occupancy.",
            },
            "config": {
                "id_col": self.id_col,
                "datetime_col": self.datetime_col,
                "target_col": self.target_col,
                "lag_hours": self.lag_hours,
                "leakage_safeguard": (
                    "All lag/rolling/EMA features are computed on a per-parking_id "
                    "series that is sorted by [parking_id, date_time] and shifted by "
                    "1 hour BEFORE any rolling statistic is applied, so no feature for "
                    "row t can see the target value at row t."
                ),
            },
        }
        return metadata

    def save_metadata(self, path: Path | str = DEFAULT_METADATA_PATH) -> None:
        """Persist `feature_metadata_` to a JSON file."""
        if not self.feature_metadata_:
            raise RuntimeError("No metadata to save — call fit() or fit_transform() first.")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.feature_metadata_, f, indent=2)
        logger.info("Feature metadata saved to: %s", path)

    # ----------------------------------------------------------------- #
    # Validation
    # ----------------------------------------------------------------- #
    def _validate_input(self, df: pd.DataFrame) -> None:
        required = set(REQUIRED_INPUT_COLUMNS)
        required.discard(self.target_col)
        required.add(self.target_col)
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"Input DataFrame is missing required column(s): {missing}")


# --------------------------------------------------------------------------- #
# CLI entry point: build features from the cleaned parquet dataset
# --------------------------------------------------------------------------- #
def main(
    input_path: Path = PROCESSED_DIR / "parking_cleaned.parquet",
    output_path: Path = DEFAULT_OUTPUT_PATH,
    metadata_path: Path = DEFAULT_METADATA_PATH,
    nan_strategy: str = "drop",
) -> pd.DataFrame:
    logger.info("Loading cleaned dataset from: %s", input_path)
    df = pd.read_parquet(input_path)

    fe = FeatureEngineer()
    features_df = fe.fit_transform(df)
    features_df = fe.handle_nans(features_df, strategy=nan_strategy)

    fe.save_metadata(metadata_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    features_df.to_parquet(output_path, index=False, engine="pyarrow")
    logger.info("Feature dataset written to: %s | shape=%s", output_path, features_df.shape)

    return features_df


if __name__ == "__main__":
    main()
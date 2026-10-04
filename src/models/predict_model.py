"""
predict_model.py
=================
Inference engine for the Smart Parking Predictor. Loads the serialized
model artifacts produced by `src/models/train_model.py` and exposes a
single high-level entry point, `predict_occupancy()`, that turns raw
recent parking history into an occupancy forecast (regression % + Low/
Medium/High class).

Two ways to call it
--------------------
1. High-level (raw data in, forecast out) — most common:

    from src.models.predict_model import predict_occupancy

    history = [
        {"parking_id": "P1", "zone": "A", "date_time": "2026-07-23 08:00:00",
         "total_slots": 100, "occupied_slots": 62, "entry_count": 14,
         "exit_count": 9, "parking_fee_collected": 120.0},
        # ... at least a few hours/days of recent history, more = better lags
    ]
    result = predict_occupancy(history)

2. Low-level (already-engineered feature rows in, forecast out) — used
   internally by the recommendation engine to avoid recomputing features:

    from src.models.predict_model import ParkingPredictor
    predictor = ParkingPredictor()
    result = predictor.predict_from_features(features_df)

Notes on forecasting the future
--------------------------------
To forecast occupancy at a `target_time` that hasn't happened yet, the
engine appends a placeholder row at `target_time` (occupied_slots unknown)
to the supplied history, so that `FeatureEngineer` can compute the lag/
rolling/EMA features for that row from real prior observations only
(never from the placeholder's own unknown occupancy — no leakage).
`entry_count` / `exit_count` / `parking_fee_collected` for that future row
are not knowable in advance either; unless the caller supplies forecast
estimates for them, the engine falls back to that parking lot's trailing
24-hour average and logs that assumption.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from src.features.build_features import FeatureEngineer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("predict_model")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"

RAW_HISTORY_COLUMNS = [
    "parking_id", "date_time", "total_slots", "occupied_slots",
    "entry_count", "exit_count", "parking_fee_collected",
]


@dataclass
class OccupancyForecast:
    parking_id: str
    target_time: pd.Timestamp
    predicted_occupancy_percent: float
    predicted_class: str
    class_probabilities: dict
    available_slots_estimate: float | None
    assumptions: list[str]

    def as_dict(self) -> dict:
        return {
            "parking_id": self.parking_id,
            "target_time": str(self.target_time),
            "predicted_occupancy_percent": round(self.predicted_occupancy_percent, 2),
            "predicted_class": self.predicted_class,
            "class_probabilities": {
                k: round(v, 4) for k, v in self.class_probabilities.items()
            },
            "available_slots_estimate": self.available_slots_estimate,
            "assumptions": self.assumptions,
        }


class ParkingPredictor:
    """
    Loads all serialized artifacts once and exposes prediction methods.
    Instantiate a single instance and reuse it across many predictions to
    avoid repeatedly hitting disk for the model files.
    """

    def __init__(self, models_dir: Path | str = MODELS_DIR):
        self.models_dir = Path(models_dir)
        self._load_artifacts()
        self.feature_engineer = FeatureEngineer()

    # ------------------------------------------------------------- #
    # Artifact loading
    # ------------------------------------------------------------- #
    def _load_artifacts(self) -> None:
        required = ["best_regressor.joblib", "best_classifier.joblib",
                    "scaler.joblib", "class_label_encoder.joblib", "model_metadata.json"]
        missing = [f for f in required if not (self.models_dir / f).exists()]
        if missing:
            raise FileNotFoundError(
                f"Missing model artifact(s) in '{self.models_dir}': {missing}. "
                "Run `python -m src.models.train_model` first."
            )

        self.regressor = joblib.load(self.models_dir / "best_regressor.joblib")
        self.classifier = joblib.load(self.models_dir / "best_classifier.joblib")
        self.scaler = joblib.load(self.models_dir / "scaler.joblib")
        self.class_label_encoder = joblib.load(self.models_dir / "class_label_encoder.joblib")

        zone_encoder_path = self.models_dir / "zone_encoder.joblib"
        self.zone_encoder = joblib.load(zone_encoder_path) if zone_encoder_path.exists() else None

        with open(self.models_dir / "model_metadata.json") as f:
            self.metadata = json.load(f)

        self.feature_columns: list[str] = self.metadata["feature_columns"]
        self.class_labels: list[str] = self.metadata["class_labels"]

        logger.info(
            "Loaded artifacts: regressor=%s, classifier=%s, %d feature columns.",
            self.metadata.get("best_regressor_name"),
            self.metadata.get("best_classifier_name"),
            len(self.feature_columns),
        )

    # ------------------------------------------------------------- #
    # High-level: raw history in -> forecast out
    # ------------------------------------------------------------- #
    def predict_occupancy(
        self,
        input_data: pd.DataFrame | list[dict] | dict,
        target_time: str | pd.Timestamp | None = None,
        forecast_overrides: dict | None = None,
    ) -> pd.DataFrame:
        """
        Predict occupancy for one or more parking lots given their recent
        raw history.

        Parameters
        ----------
        input_data : DataFrame | list[dict] | dict
            Raw historical rows with columns: parking_id, date_time,
            total_slots, occupied_slots, entry_count, exit_count,
            parking_fee_collected, and optionally zone. More history
            (ideally 7+ days) yields more reliable lag/rolling features.
        target_time : str | Timestamp, optional
            The future timestamp to forecast. Defaults to one hour after
            each parking_id's latest observed timestamp.
        forecast_overrides : dict, optional
            Per-parking_id known/estimated future inputs, e.g.
            {"P1": {"entry_count": 12, "exit_count": 8, "parking_fee_collected": 90}}.
            Anything not supplied falls back to that lot's trailing
            24-hour average (and is flagged in `assumptions`).

        Returns
        -------
        pd.DataFrame
            One row per parking_id with predicted_occupancy_percent,
            predicted_class, class_probabilities, available_slots_estimate,
            and assumptions.
        """
        df = self._coerce_to_dataframe(input_data)
        self._validate_raw_columns(df)

        df["date_time"] = pd.to_datetime(df["date_time"])
        df = df.sort_values(["parking_id", "date_time"]).reset_index(drop=True)
        df["occupancy_rate_percent"] = (
            df["occupied_slots"] / df["total_slots"].replace(0, np.nan) * 100
        ).fillna(0.0)

        forecast_overrides = forecast_overrides or {}
        results: list[OccupancyForecast] = []

        for parking_id, group in df.groupby("parking_id", sort=False, observed=True):
            if group.empty:
                continue
            group = group.sort_values("date_time").reset_index(drop=True)
            last_row = group.iloc[-1]
            this_target_time = (
                pd.Timestamp(target_time) if target_time is not None
                else last_row["date_time"] + pd.Timedelta(hours=1)
            )

            placeholder, assumptions = self._build_placeholder_row(
                group, parking_id, this_target_time, forecast_overrides.get(parking_id, {})
            )

            extended = pd.concat([group, placeholder], ignore_index=True)
            forecast = self._predict_single(extended, parking_id, this_target_time, assumptions)
            results.append(forecast)

        return pd.DataFrame([r.as_dict() for r in results])

    def _build_placeholder_row(
        self,
        history: pd.DataFrame,
        parking_id: Any,
        target_time: pd.Timestamp,
        overrides: dict,
    ) -> tuple[pd.DataFrame, list[str]]:
        assumptions: list[str] = []
        recent = history[history["date_time"] >= history["date_time"].max() - pd.Timedelta(hours=24)]

        def resolve(field: str, fallback_series: pd.Series) -> float:
            if field in overrides:
                return overrides[field]
            assumptions.append(
                f"{field} not provided for target_time; used trailing 24h average "
                f"({fallback_series.mean():.2f})."
            )
            return float(fallback_series.mean()) if len(fallback_series) else 0.0

        row = {
            "parking_id": parking_id,
            "date_time": target_time,
            "total_slots": overrides.get("total_slots", history["total_slots"].iloc[-1]),
            "occupied_slots": np.nan,  # unknown — this is what we're predicting
            "entry_count": resolve("entry_count", recent["entry_count"]),
            "exit_count": resolve("exit_count", recent["exit_count"]),
            "parking_fee_collected": resolve("parking_fee_collected", recent["parking_fee_collected"]),
            "occupancy_rate_percent": np.nan,
        }
        if "zone" in history.columns:
            row["zone"] = overrides.get("zone", history["zone"].iloc[-1])

        return pd.DataFrame([row]), assumptions

    def _predict_single(
        self, extended_history: pd.DataFrame, parking_id: Any,
        target_time: pd.Timestamp, assumptions: list[str],
    ) -> OccupancyForecast:
        engineered = self.feature_engineer.fit_transform(extended_history)
        target_row = engineered[
            (engineered["parking_id"] == parking_id) & (engineered["date_time"] == target_time)
        ]
        if target_row.empty:
            raise RuntimeError(
                f"Could not locate engineered feature row for parking_id={parking_id} "
                f"at target_time={target_time}."
            )

        if self.zone_encoder is not None and "zone" in target_row.columns:
            target_row = target_row.copy()
            zone_val = str(target_row["zone"].iloc[0])
            target_row["zone_encoded"] = (
                self.zone_encoder.transform([zone_val])[0]
                if zone_val in self.zone_encoder.classes_
                else -1
            )
            if zone_val not in self.zone_encoder.classes_:
                assumptions.append(f"Unseen zone '{zone_val}' — encoded as -1 (unknown).")

        X = self._select_and_align_features(target_row)

        reg_input = self.scaler.transform(X) if isinstance(self.regressor, LinearRegression) else X
        predicted_occupancy = float(self.regressor.predict(reg_input)[0])
        predicted_occupancy = float(np.clip(predicted_occupancy, 0, 100))

        # Classification candidates are always tree-based (see train_model.py),
        # so classifier inputs are never scaled.
        class_probs_arr = self.classifier.predict_proba(X)[0]
        class_pred_idx = int(np.argmax(class_probs_arr))
        predicted_class = self.class_label_encoder.inverse_transform([class_pred_idx])[0]
        class_probabilities = {
            label: float(p) for label, p in zip(self.class_label_encoder.classes_, class_probs_arr)
        }

        total_slots = float(target_row["total_slots"].iloc[0])
        available_slots_estimate = round(total_slots * (1 - predicted_occupancy / 100), 1)

        return OccupancyForecast(
            parking_id=str(parking_id),
            target_time=target_time,
            predicted_occupancy_percent=predicted_occupancy,
            predicted_class=str(predicted_class),
            class_probabilities=class_probabilities,
            available_slots_estimate=available_slots_estimate,
            assumptions=assumptions,
        )

    # ------------------------------------------------------------- #
    # Low-level: pre-engineered features in -> forecast out
    # ------------------------------------------------------------- #
    def predict_from_features(self, features_df: pd.DataFrame) -> pd.DataFrame:
        """
        Predict directly from an already feature-engineered DataFrame
        (e.g. the output of `FeatureEngineer.transform()` or a slice of
        `data/processed/parking_features.parquet`). Skips re-running the
        feature pipeline — useful for batch scoring or the recommendation
        engine, which already has engineered features on hand.
        """
        X = self._select_and_align_features(features_df)
        reg_input = self.scaler.transform(X) if isinstance(self.regressor, LinearRegression) else X

        occupancy_preds = np.clip(self.regressor.predict(reg_input), 0, 100)
        class_probs = self.classifier.predict_proba(X)
        class_pred_idx = np.argmax(class_probs, axis=1)
        class_preds = self.class_label_encoder.inverse_transform(class_pred_idx)

        out = features_df.copy()
        out["predicted_occupancy_percent"] = occupancy_preds
        out["predicted_class"] = class_preds
        return out

    # ------------------------------------------------------------- #
    # Helpers
    # ------------------------------------------------------------- #
    def _select_and_align_features(self, df: pd.DataFrame) -> pd.DataFrame:
        missing = [c for c in self.feature_columns if c not in df.columns]
        for c in missing:
            df[c] = 0.0  # graceful fallback for features that couldn't be computed
        return df[self.feature_columns].fillna(0.0)

    @staticmethod
    def _coerce_to_dataframe(input_data: pd.DataFrame | list[dict] | dict) -> pd.DataFrame:
        if isinstance(input_data, pd.DataFrame):
            return input_data.copy()
        if isinstance(input_data, dict):
            return pd.DataFrame([input_data])
        if isinstance(input_data, list):
            return pd.DataFrame(input_data)
        raise TypeError(f"Unsupported input_data type: {type(input_data)}")

    @staticmethod
    def _validate_raw_columns(df: pd.DataFrame) -> None:
        missing = [c for c in RAW_HISTORY_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"input_data is missing required column(s): {missing}")


# --------------------------------------------------------------------------- #
# Module-level convenience wrapper (singleton predictor)
# --------------------------------------------------------------------------- #
_predictor_singleton: ParkingPredictor | None = None


def _get_predictor() -> ParkingPredictor:
    global _predictor_singleton
    if _predictor_singleton is None:
        _predictor_singleton = ParkingPredictor()
    return _predictor_singleton


def predict_occupancy(
    input_data: pd.DataFrame | list[dict] | dict,
    target_time: str | pd.Timestamp | None = None,
    forecast_overrides: dict | None = None,
) -> pd.DataFrame:
    """
    Module-level convenience wrapper around `ParkingPredictor.predict_occupancy`.
    Loads (and caches) the model artifacts on first call.

    See `ParkingPredictor.predict_occupancy` for full parameter docs.
    """
    predictor = _get_predictor()
    return predictor.predict_occupancy(
        input_data, target_time=target_time, forecast_overrides=forecast_overrides
    )


if __name__ == "__main__":
    # Minimal manual smoke test — requires trained artifacts in models/.
    import sys

    example_history = [
        {
            "parking_id": "P1", "zone": "A",
            "date_time": (pd.Timestamp.now() - pd.Timedelta(hours=h)).isoformat(),
            "total_slots": 100,
            "occupied_slots": int(50 + 20 * np.sin(h / 3)),
            "entry_count": 10, "exit_count": 8, "parking_fee_collected": 100.0,
        }
        for h in range(48, 0, -1)
    ]
    try:
        result = predict_occupancy(example_history)
        print(result.to_string(index=False))
    except FileNotFoundError as e:
        print(f"[predict_model demo] {e}", file=sys.stderr)
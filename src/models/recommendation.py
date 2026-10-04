"""
recommendation.py
==================
Recommends an alternative parking lot when a person's intended lot is
forecast to be nearly full, using the trained models from
`src/models/train_model.py` via the inference wrapper in
`src/models/predict_model.py`.

Logic
-----
1. Forecast occupancy at `target_time` for `current_parking_id`.
2. If predicted occupancy <= 85%, the lot is fine — no recommendation needed.
3. If predicted occupancy > 85%, forecast occupancy for other candidate lots
   (same zone first, then nearby/other zones as a fallback — the dataset
   has no lat/long, so "nearby" is approximated via zone grouping, with an
   optional explicit `zone_adjacency` map for a real adjacency graph).
4. Keep candidates with predicted occupancy < 70%, rank them, and return the
   top matches with recommended parking ID, estimated available slots,
   expected occupancy rate, and a confidence score.

Usage
-----
    from src.models.recommendation import recommend_parking

    recommend_parking(
        current_parking_id="P1",
        target_time="2026-07-24 18:00:00",
        zone="A",
    )
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from src.models.predict_model import ParkingPredictor

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("recommendation")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
DEFAULT_HISTORY_PATH = PROCESSED_DIR / "parking_cleaned.parquet"

HIGH_OCCUPANCY_THRESHOLD = 85.0
LOW_OCCUPANCY_THRESHOLD = 70.0
HISTORY_LOOKBACK_HOURS = 24 * 14  # 2 weeks of context for lag/rolling features


@dataclass
class ParkingRecommendation:
    parking_id: str
    zone: str | None
    target_time: pd.Timestamp
    expected_occupancy_rate: float
    available_slots: float
    confidence_score: float
    match_type: str  # "same_zone" | "nearby_zone"

    def as_dict(self) -> dict:
        return {
            "parking_id": self.parking_id,
            "zone": self.zone,
            "target_time": str(self.target_time),
            "expected_occupancy_rate": round(self.expected_occupancy_rate, 2),
            "available_slots": round(self.available_slots, 1),
            "confidence_score": round(self.confidence_score, 3),
            "match_type": self.match_type,
        }


@dataclass
class RecommendationResult:
    current_parking_id: str
    target_time: pd.Timestamp
    current_predicted_occupancy: float
    needs_recommendation: bool
    recommendations: list[ParkingRecommendation] = field(default_factory=list)
    message: str = ""

    def as_dict(self) -> dict:
        return {
            "current_parking_id": self.current_parking_id,
            "target_time": str(self.target_time),
            "current_predicted_occupancy": round(self.current_predicted_occupancy, 2),
            "needs_recommendation": self.needs_recommendation,
            "message": self.message,
            "recommendations": [r.as_dict() for r in self.recommendations],
        }


class RecommendationEngine:
    """
    Wraps a `ParkingPredictor` plus a historical dataset of all parking lots
    to forecast and rank alternative parking options.
    """

    def __init__(
        self,
        history_path: Path | str = DEFAULT_HISTORY_PATH,
        predictor: ParkingPredictor | None = None,
        high_threshold: float = HIGH_OCCUPANCY_THRESHOLD,
        low_threshold: float = LOW_OCCUPANCY_THRESHOLD,
    ):
        self.history_path = Path(history_path)
        self.predictor = predictor or ParkingPredictor()
        self.high_threshold = high_threshold
        self.low_threshold = low_threshold
        self._history_df: pd.DataFrame | None = None

    # ------------------------------------------------------------- #
    # Data access
    # ------------------------------------------------------------- #
    def _load_history(self) -> pd.DataFrame:
        if self._history_df is None:
            if not self.history_path.exists():
                raise FileNotFoundError(
                    f"Historical dataset not found at '{self.history_path}'. "
                    "Run the data ingestion pipeline (src/data/make_dataset.py) first."
                )
            df = pd.read_parquet(self.history_path)
            df["date_time"] = pd.to_datetime(df["date_time"])
            self._history_df = df.sort_values(["parking_id", "date_time"]).reset_index(drop=True)
        return self._history_df

    def _lot_zone_map(self) -> dict:
        df = self._load_history()
        if "zone" not in df.columns:
            return {}
        return df.groupby("parking_id")["zone"].last().to_dict()

    def _recent_history_for_lot(self, parking_id: str, as_of: pd.Timestamp) -> pd.DataFrame:
        df = self._load_history()
        lot_history = df[
            (df["parking_id"] == parking_id)
            & (df["date_time"] <= as_of)
            & (df["date_time"] >= as_of - pd.Timedelta(hours=HISTORY_LOOKBACK_HOURS))
        ]
        return lot_history

    # ------------------------------------------------------------- #
    # Core recommendation logic
    # ------------------------------------------------------------- #
    def recommend_parking(
        self,
        current_parking_id: str,
        target_time: str | pd.Timestamp,
        zone: str | None = None,
        top_n: int = 3,
        zone_adjacency: dict | None = None,
    ) -> RecommendationResult:
        """
        Parameters
        ----------
        current_parking_id : str
            The parking lot the user originally intended to use.
        target_time : str | Timestamp
            The time to forecast occupancy for.
        zone : str, optional
            The zone of `current_parking_id`. If omitted, it is looked up
            from the historical dataset.
        top_n : int
            Max number of alternative recommendations to return.
        zone_adjacency : dict, optional
            Explicit {zone: [nearby_zone, ...]} adjacency map. If omitted,
            "nearby" falls back to searching all other zones once same-zone
            candidates are exhausted (the dataset has no geocoordinates).

        Returns
        -------
        RecommendationResult
        """
        target_time = pd.Timestamp(target_time)
        zone_map = self._lot_zone_map()
        current_zone = zone or zone_map.get(current_parking_id)

        current_occupancy = self._forecast_lot(current_parking_id, target_time)
        if current_occupancy is None:
            raise ValueError(
                f"Could not forecast occupancy for '{current_parking_id}' — insufficient "
                "history found in the dataset."
            )

        logger.info(
            "Forecast occupancy for %s @ %s: %.1f%% (zone=%s)",
            current_parking_id, target_time, current_occupancy, current_zone,
        )

        if current_occupancy <= self.high_threshold:
            return RecommendationResult(
                current_parking_id=current_parking_id,
                target_time=target_time,
                current_predicted_occupancy=current_occupancy,
                needs_recommendation=False,
                recommendations=[],
                message=(
                    f"{current_parking_id} is forecast at {current_occupancy:.1f}% occupancy "
                    f"(<= {self.high_threshold}% threshold) — no alternative needed."
                ),
            )

        # Build the candidate lot list: same zone first, then other zones.
        all_lots = [pid for pid in zone_map if pid != current_parking_id] if zone_map else [
            pid for pid in self._load_history()["parking_id"].unique() if pid != current_parking_id
        ]

        if current_zone is not None and zone_map:
            nearby_zones = set((zone_adjacency or {}).get(current_zone, []))
            same_zone_lots = [pid for pid in all_lots if zone_map.get(pid) == current_zone]
            nearby_zone_lots = [
                pid for pid in all_lots
                if zone_map.get(pid) != current_zone and (not nearby_zones or zone_map.get(pid) in nearby_zones)
            ]
        else:
            same_zone_lots, nearby_zone_lots = [], all_lots

        candidates: list[ParkingRecommendation] = []
        candidates.extend(
            self._evaluate_candidates(same_zone_lots, target_time, zone_map, match_type="same_zone")
        )
        if len(candidates) < top_n:
            candidates.extend(
                self._evaluate_candidates(
                    nearby_zone_lots, target_time, zone_map, match_type="nearby_zone"
                )
            )

        candidates.sort(key=lambda c: (c.expected_occupancy_rate, -c.confidence_score))
        top_candidates = candidates[:top_n]

        message = (
            f"{current_parking_id} is forecast at {current_occupancy:.1f}% occupancy "
            f"(> {self.high_threshold}% threshold)."
        )
        if not top_candidates:
            message += " No nearby lot currently forecasts below the low-occupancy threshold."

        return RecommendationResult(
            current_parking_id=current_parking_id,
            target_time=target_time,
            current_predicted_occupancy=current_occupancy,
            needs_recommendation=True,
            recommendations=top_candidates,
            message=message,
        )

    # ------------------------------------------------------------- #
    # Internals
    # ------------------------------------------------------------- #
    def _evaluate_candidates(
        self, lot_ids: list[str], target_time: pd.Timestamp, zone_map: dict, match_type: str
    ) -> list[ParkingRecommendation]:
        results = []
        for pid in lot_ids:
            occupancy, available_slots, confidence = self._forecast_lot_detailed(pid, target_time)
            if occupancy is None:
                continue
            if occupancy < self.low_threshold:
                results.append(
                    ParkingRecommendation(
                        parking_id=pid,
                        zone=zone_map.get(pid),
                        target_time=target_time,
                        expected_occupancy_rate=occupancy,
                        available_slots=available_slots,
                        confidence_score=confidence,
                        match_type=match_type,
                    )
                )
        return results

    def _forecast_lot(self, parking_id: str, target_time: pd.Timestamp) -> float | None:
        occupancy, _, _ = self._forecast_lot_detailed(parking_id, target_time)
        return occupancy

    def _forecast_lot_detailed(
        self, parking_id: str, target_time: pd.Timestamp
    ) -> tuple[float | None, float | None, float]:
        history = self._recent_history_for_lot(parking_id, target_time)
        if history.empty:
            logger.warning("No history found for parking_id=%s before %s.", parking_id, target_time)
            return None, None, 0.0

        result_df = self.predictor.predict_occupancy(history, target_time=target_time)
        if result_df.empty:
            return None, None, 0.0

        row = result_df.iloc[0]
        occupancy = float(row["predicted_occupancy_percent"])
        available_slots = row["available_slots_estimate"]
        # Confidence: the classifier's predicted probability for its own
        # predicted class, i.e. how "sure" the model is about the bucket
        # (Low/Medium/High) this forecast falls into.
        confidence = float(max(row["class_probabilities"].values()))

        return occupancy, available_slots, confidence


# --------------------------------------------------------------------------- #
# Module-level convenience wrapper (singleton engine)
# --------------------------------------------------------------------------- #
_engine_singleton: RecommendationEngine | None = None


def _get_engine() -> RecommendationEngine:
    global _engine_singleton
    if _engine_singleton is None:
        _engine_singleton = RecommendationEngine()
    return _engine_singleton


def recommend_parking(
    current_parking_id: str,
    target_time: str | pd.Timestamp,
    zone: str | None = None,
    top_n: int = 3,
    zone_adjacency: dict | None = None,
) -> dict:
    """
    Module-level convenience wrapper around
    `RecommendationEngine.recommend_parking`. Loads (and caches) the
    predictor and historical dataset on first call.

    Returns a plain dict (JSON-serializable) — see `RecommendationResult.as_dict()`.
    """
    engine = _get_engine()
    result = engine.recommend_parking(
        current_parking_id=current_parking_id,
        target_time=target_time,
        zone=zone,
        top_n=top_n,
        zone_adjacency=zone_adjacency,
    )
    return result.as_dict()


if __name__ == "__main__":
    import json
    import sys

    try:
        # The dataset contains parking_ids: Commercial, Hospital, Mall, Office, Residential.
        # Using 'Mall' with a target time from the end of the dataset.
        output = recommend_parking(
            current_parking_id="Mall",
            target_time=pd.Timestamp("2024-04-26 15:00:00"),
            zone="Mall",
        )
        print(json.dumps(output, indent=2, default=str))
    except FileNotFoundError as e:
        print(f"[recommendation demo] {e}", file=sys.stderr)
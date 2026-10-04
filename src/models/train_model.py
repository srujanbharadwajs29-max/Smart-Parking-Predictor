"""
train_model.py
===============
Trains and benchmarks regression and classification models for the Smart
Parking Predictor, tunes the best tree-based model with Optuna, extracts
SHAP feature importances, and serializes the winning artifacts to `models/`.

Pipeline
--------
1. Load engineered features (`data/processed/parking_features.parquet`).
2. Chronological (no-shuffle) 80/20 train/test split.
3. Regression benchmark on `occupancy_rate_percent`:
   Linear Regression, Random Forest, XGBoost, LightGBM, CatBoost.
   Metrics: R2, RMSE, MAE.
4. Classification benchmark on a derived Low/Medium/High occupancy label:
   Random Forest, XGBoost, LightGBM.
   Metrics: Accuracy, Precision, Recall, F1 (macro), ROC-AUC (OVR).
5. Optuna hyperparameter tuning of the best tree-based model from each task.
6. SHAP TreeExplainer feature importance for the tuned regression model.
7. Serialize best pipelines (model + scaler + encoders + feature list +
   classification thresholds) as .joblib artifacts in `models/`.

Usage
-----
    python -m src.models.train_model
    python src/models/train_model.py --n-trials 30
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import optuna
import pandas as pd
import shap
from catboost import CatBoostRegressor
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import LabelEncoder, StandardScaler
from xgboost import XGBClassifier, XGBRegressor

optuna.logging.set_verbosity(optuna.logging.WARNING)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("train_model")

# --------------------------------------------------------------------------- #
# Paths & config
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"

DEFAULT_INPUT_PATH = PROCESSED_DIR / "parking_features.parquet"

TARGET_REG = "occupancy_rate_percent"
TARGET_CLS = "occupancy_class"
DATETIME_COL = "date_time"
ID_COL = "parking_id"

# Non-feature / leakage-prone columns to exclude from X.
LEAKY_OR_ID_COLS = [
    "occupancy_rate_percent",  # regression target itself
    "occupancy_class",         # classification target itself
    "occupied_slots",          # directly determines occupancy_rate_percent -> leakage
    "available_slots",         # derived from occupied_slots -> leakage
    "parking_id",
    "date_time",
    "zone",  # kept out of the numeric matrix; encoded separately if present
]

# Occupancy-class thresholds (percent). Configurable so the boundary is a
# single source of truth shared between training and inference.
CLASS_THRESHOLDS = {"low_max": 40.0, "medium_max": 70.0}
CLASS_LABELS = ["Low", "Medium", "High"]

RANDOM_STATE = 42


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def occupancy_to_class(occupancy_pct: pd.Series, thresholds: dict = CLASS_THRESHOLDS) -> pd.Series:
    """Bucket a continuous occupancy_rate_percent series into Low/Medium/High."""
    bins = [-np.inf, thresholds["low_max"], thresholds["medium_max"], np.inf]
    return pd.cut(occupancy_pct, bins=bins, labels=CLASS_LABELS, right=True)


def chronological_split(
    df: pd.DataFrame, datetime_col: str = DATETIME_COL, train_frac: float = 0.8
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split a DataFrame chronologically (no shuffling): the first `train_frac`
    of rows by timestamp become train, the remainder become test. A single
    global cutoff timestamp is used across all parking_ids so that no test
    row precedes any train row in time.
    """
    df = df.sort_values(datetime_col).reset_index(drop=True)
    cutoff_idx = int(len(df) * train_frac)
    cutoff_time = df.iloc[cutoff_idx][datetime_col]

    train = df[df[datetime_col] < cutoff_time].reset_index(drop=True)
    test = df[df[datetime_col] >= cutoff_time].reset_index(drop=True)

    logger.info(
        "Chronological split @ %s -> train=%d rows (%.1f%%), test=%d rows (%.1f%%)",
        cutoff_time, len(train), 100 * len(train) / len(df),
        len(test), 100 * len(test) / len(df),
    )
    return train, test


def get_feature_columns(df: pd.DataFrame, exclude: list[str] = LEAKY_OR_ID_COLS) -> list[str]:
    """Numeric feature columns available for modeling (excludes targets/IDs/leaky cols)."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    return [c for c in numeric_cols if c not in exclude]


# --------------------------------------------------------------------------- #
# Result containers
# --------------------------------------------------------------------------- #
@dataclass
class RegressionResult:
    model_name: str
    r2: float
    rmse: float
    mae: float

    def as_dict(self) -> dict:
        return {"model": self.model_name, "R2": self.r2, "RMSE": self.rmse, "MAE": self.mae}


@dataclass
class ClassificationResult:
    model_name: str
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float | None

    def as_dict(self) -> dict:
        return {
            "model": self.model_name,
            "Accuracy": self.accuracy,
            "Precision": self.precision,
            "Recall": self.recall,
            "F1": self.f1,
            "ROC_AUC": self.roc_auc,
        }


@dataclass
class TrainingArtifacts:
    """Everything needed to reproduce inference downstream."""
    best_regressor_name: str = ""
    best_classifier_name: str = ""
    feature_columns: list[str] = field(default_factory=list)
    class_thresholds: dict = field(default_factory=lambda: dict(CLASS_THRESHOLDS))
    class_labels: list[str] = field(default_factory=lambda: list(CLASS_LABELS))
    regression_leaderboard: list[dict] = field(default_factory=list)
    classification_leaderboard: list[dict] = field(default_factory=list)
    best_regressor_params: dict = field(default_factory=dict)
    best_classifier_params: dict = field(default_factory=dict)
    shap_feature_importance: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Trainer
# --------------------------------------------------------------------------- #
class ModelTrainer:
    """
    Orchestrates the dual-task (regression + classification) benchmark,
    Optuna tuning of the best tree-based model per task, SHAP explainability,
    and artifact serialization.
    """

    def __init__(
        self,
        models_dir: Path = MODELS_DIR,
        random_state: int = RANDOM_STATE,
        n_trials: int = 25,
    ):
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.random_state = random_state
        self.n_trials = n_trials

        self.feature_columns: list[str] = []
        self.scaler: StandardScaler | None = None
        self.zone_encoder: LabelEncoder | None = None

        self.regression_models: dict[str, Any] = {}
        self.classification_models: dict[str, Any] = {}
        self.regression_results: list[RegressionResult] = []
        self.classification_results: list[ClassificationResult] = []

        self.best_regressor_name: str | None = None
        self.best_regressor: Any = None
        self.best_classifier_name: str | None = None
        self.best_classifier: Any = None

        self.artifacts = TrainingArtifacts()

    # ------------------------------------------------------------- #
    # Data prep
    # ------------------------------------------------------------- #
    def prepare_data(self, df: pd.DataFrame) -> dict:
        df = df.copy()
        df[TARGET_CLS] = occupancy_to_class(df[TARGET_REG])

        # Optional zone label-encoding as an extra numeric feature.
        if "zone" in df.columns:
            self.zone_encoder = LabelEncoder()
            df["zone_encoded"] = self.zone_encoder.fit_transform(df["zone"].astype(str))

        train_df, test_df = chronological_split(df)

        self.feature_columns = get_feature_columns(train_df)
        logger.info("Using %d feature columns: %s", len(self.feature_columns), self.feature_columns)

        X_train = train_df[self.feature_columns].fillna(0)
        X_test = test_df[self.feature_columns].fillna(0)

        y_train_reg = train_df[TARGET_REG]
        y_test_reg = test_df[TARGET_REG]
        y_train_cls = train_df[TARGET_CLS]
        y_test_cls = test_df[TARGET_CLS]

        self.scaler = StandardScaler()
        X_train_scaled = pd.DataFrame(
            self.scaler.fit_transform(X_train), columns=self.feature_columns, index=X_train.index
        )
        X_test_scaled = pd.DataFrame(
            self.scaler.transform(X_test), columns=self.feature_columns, index=X_test.index
        )

        self.artifacts.feature_columns = self.feature_columns

        return {
            "X_train": X_train, "X_test": X_test,
            "X_train_scaled": X_train_scaled, "X_test_scaled": X_test_scaled,
            "y_train_reg": y_train_reg, "y_test_reg": y_test_reg,
            "y_train_cls": y_train_cls, "y_test_cls": y_test_cls,
        }

    # ------------------------------------------------------------- #
    # Regression benchmark
    # ------------------------------------------------------------- #
    def train_regressors(self, data: dict) -> pd.DataFrame:
        logger.info("=" * 70)
        logger.info("Training regression benchmark (target=%s)", TARGET_REG)
        logger.info("=" * 70)

        X_train, X_test = data["X_train"], data["X_test"]
        X_train_s, X_test_s = data["X_train_scaled"], data["X_test_scaled"]
        y_train, y_test = data["y_train_reg"], data["y_test_reg"]

        candidates = {
            "LinearRegression": (LinearRegression(), True),
            "RandomForest": (
                RandomForestRegressor(
                    n_estimators=300, max_depth=12, random_state=self.random_state, n_jobs=-1
                ), False,
            ),
            "XGBoost": (
                XGBRegressor(
                    n_estimators=400, max_depth=6, learning_rate=0.05,
                    subsample=0.8, colsample_bytree=0.8,
                    random_state=self.random_state, n_jobs=-1, verbosity=0,
                ), False,
            ),
            "LightGBM": (
                LGBMRegressor(
                    n_estimators=400, max_depth=-1, learning_rate=0.05,
                    random_state=self.random_state, n_jobs=-1, verbose=-1,
                ), False,
            ),
            "CatBoost": (
                CatBoostRegressor(
                    iterations=400, depth=6, learning_rate=0.05,
                    random_state=self.random_state, verbose=False,
                ), False,
            ),
        }

        for name, (model, use_scaled) in candidates.items():
            Xtr = X_train_s if use_scaled else X_train
            Xte = X_test_s if use_scaled else X_test
            logger.info("Training %s ...", name)
            model.fit(Xtr, y_train)
            preds = model.predict(Xte)

            result = RegressionResult(
                model_name=name,
                r2=float(r2_score(y_test, preds)),
                rmse=float(np.sqrt(mean_squared_error(y_test, preds))),
                mae=float(mean_absolute_error(y_test, preds)),
            )
            self.regression_results.append(result)
            self.regression_models[name] = model
            logger.info(
                "%-15s R2=%.4f  RMSE=%.4f  MAE=%.4f", name, result.r2, result.rmse, result.mae
            )

        leaderboard = pd.DataFrame([r.as_dict() for r in self.regression_results]).sort_values(
            "RMSE"
        ).reset_index(drop=True)
        self.artifacts.regression_leaderboard = leaderboard.to_dict(orient="records")
        logger.info("Regression leaderboard:\n%s", leaderboard.to_string(index=False))
        return leaderboard

    # ------------------------------------------------------------- #
    # Classification benchmark
    # ------------------------------------------------------------- #
    def train_classifiers(self, data: dict) -> pd.DataFrame:
        logger.info("=" * 70)
        logger.info("Training classification benchmark (target=%s)", TARGET_CLS)
        logger.info("=" * 70)

        X_train, X_test = data["X_train"], data["X_test"]
        y_train, y_test = data["y_train_cls"], data["y_test_cls"]

        label_encoder = LabelEncoder()
        label_encoder.fit(CLASS_LABELS)
        y_train_enc = label_encoder.transform(y_train.astype(str))
        y_test_enc = label_encoder.transform(y_test.astype(str))
        self.class_label_encoder = label_encoder

        candidates = {
            "RandomForest": RandomForestClassifier(
                n_estimators=300, max_depth=12, random_state=self.random_state, n_jobs=-1
            ),
            "XGBoost": XGBClassifier(
                n_estimators=400, max_depth=6, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8,
                random_state=self.random_state, n_jobs=-1, verbosity=0,
                eval_metric="mlogloss",
            ),
            "LightGBM": LGBMClassifier(
                n_estimators=400, max_depth=-1, learning_rate=0.05,
                random_state=self.random_state, n_jobs=-1, verbose=-1,
            ),
        }

        for name, model in candidates.items():
            logger.info("Training %s classifier ...", name)
            model.fit(X_train, y_train_enc)
            preds = model.predict(X_test)
            probs = model.predict_proba(X_test)

            try:
                roc_auc = float(
                    roc_auc_score(y_test_enc, probs, multi_class="ovr", average="macro")
                )
            except ValueError:
                roc_auc = None

            result = ClassificationResult(
                model_name=name,
                accuracy=float(accuracy_score(y_test_enc, preds)),
                precision=float(precision_score(y_test_enc, preds, average="macro", zero_division=0)),
                recall=float(recall_score(y_test_enc, preds, average="macro", zero_division=0)),
                f1=float(f1_score(y_test_enc, preds, average="macro", zero_division=0)),
                roc_auc=roc_auc,
            )
            self.classification_results.append(result)
            self.classification_models[name] = model
            logger.info(
                "%-15s Acc=%.4f  Prec=%.4f  Rec=%.4f  F1=%.4f  ROC-AUC=%s",
                name, result.accuracy, result.precision, result.recall, result.f1,
                f"{roc_auc:.4f}" if roc_auc is not None else "N/A",
            )

        leaderboard = pd.DataFrame(
            [r.as_dict() for r in self.classification_results]
        ).sort_values("F1", ascending=False).reset_index(drop=True)
        self.artifacts.classification_leaderboard = leaderboard.to_dict(orient="records")
        logger.info("Classification leaderboard:\n%s", leaderboard.to_string(index=False))
        return leaderboard

    # ------------------------------------------------------------- #
    # Optuna tuning of the best tree-based model per task
    # ------------------------------------------------------------- #
    def _select_best_tree_model_name(
        self, leaderboard: pd.DataFrame, metric: str, ascending: bool, exclude: list[str]
    ) -> str:
        eligible = leaderboard[~leaderboard["model"].isin(exclude)]
        eligible = eligible.sort_values(metric, ascending=ascending)
        return eligible.iloc[0]["model"]

    def tune_best_regressor(self, data: dict, reg_leaderboard: pd.DataFrame) -> None:
        best_name = self._select_best_tree_model_name(
            reg_leaderboard, metric="RMSE", ascending=True, exclude=["LinearRegression"]
        )
        logger.info("Tuning best tree-based regressor with Optuna: %s", best_name)

        X_train, X_test = data["X_train"], data["X_test"]
        y_train, y_test = data["y_train_reg"], data["y_test_reg"]

        def objective(trial: optuna.Trial) -> float:
            n_estimators = trial.suggest_int("n_estimators", 150, 600)
            max_depth = trial.suggest_int("max_depth", 3, 12)

            if best_name == "XGBoost":
                model = XGBRegressor(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    learning_rate=trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                    subsample=trial.suggest_float("subsample", 0.6, 1.0),
                    colsample_bytree=trial.suggest_float("colsample_bytree", 0.6, 1.0),
                    random_state=self.random_state, n_jobs=-1, verbosity=0,
                )
            elif best_name == "LightGBM":
                model = LGBMRegressor(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    learning_rate=trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                    num_leaves=trial.suggest_int("num_leaves", 15, 127),
                    random_state=self.random_state, n_jobs=-1, verbose=-1,
                )
            elif best_name == "CatBoost":
                model = CatBoostRegressor(
                    iterations=n_estimators,
                    depth=max_depth,
                    learning_rate=trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                    random_state=self.random_state,
                    verbose=False,
                )
            else:  # RandomForest fallback (no learning_rate param)
                model = RandomForestRegressor(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    random_state=self.random_state, n_jobs=-1,
                )

            model.fit(X_train, y_train)
            preds = model.predict(X_test)
            return float(np.sqrt(mean_squared_error(y_test, preds)))

        study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(
            seed=self.random_state
        ))
        study.optimize(objective, n_trials=self.n_trials, show_progress_bar=False)

        logger.info("Best %s RMSE after tuning: %.4f | params: %s",
                    best_name, study.best_value, study.best_params)

        self.best_regressor_name = best_name
        self.best_regressor = self._instantiate_tuned_regressor(best_name, study.best_params)
        self.best_regressor.fit(X_train, y_train)
        self.artifacts.best_regressor_name = best_name
        self.artifacts.best_regressor_params = study.best_params

    def _instantiate_tuned_regressor(self, name: str, params: dict) -> Any:
        params = dict(params)
        if name == "XGBoost":
            return XGBRegressor(random_state=self.random_state, n_jobs=-1, verbosity=0, **params)
        if name == "LightGBM":
            return LGBMRegressor(random_state=self.random_state, n_jobs=-1, verbose=-1, **params)
        if name == "CatBoost":
            return CatBoostRegressor(
                iterations=params.pop("n_estimators"),
                depth=params.pop("max_depth"),
                learning_rate=params.pop("learning_rate"),
                random_state=self.random_state, verbose=False,
            )
        return RandomForestRegressor(random_state=self.random_state, n_jobs=-1, **params)

    def tune_best_classifier(self, data: dict, cls_leaderboard: pd.DataFrame) -> None:
        best_name = self._select_best_tree_model_name(
            cls_leaderboard, metric="F1", ascending=False, exclude=[]
        )
        logger.info("Tuning best tree-based classifier with Optuna: %s", best_name)

        X_train, X_test = data["X_train"], data["X_test"]
        y_train = self.class_label_encoder.transform(data["y_train_cls"].astype(str))
        y_test = self.class_label_encoder.transform(data["y_test_cls"].astype(str))

        def objective(trial: optuna.Trial) -> float:
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 150, 600),
                "max_depth": trial.suggest_int("max_depth", 3, 12),
                "random_state": self.random_state,
            }
            if best_name == "XGBoost":
                model = XGBClassifier(
                    learning_rate=trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                    subsample=trial.suggest_float("subsample", 0.6, 1.0),
                    colsample_bytree=trial.suggest_float("colsample_bytree", 0.6, 1.0),
                    n_jobs=-1, verbosity=0, eval_metric="mlogloss", **params,
                )
            elif best_name == "LightGBM":
                model = LGBMClassifier(
                    learning_rate=trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                    num_leaves=trial.suggest_int("num_leaves", 15, 127),
                    n_jobs=-1, verbose=-1, **params,
                )
            else:  # RandomForest
                model = RandomForestClassifier(n_jobs=-1, **params)

            model.fit(X_train, y_train)
            preds = model.predict(X_test)
            return float(f1_score(y_test, preds, average="macro", zero_division=0))

        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(
            seed=self.random_state
        ))
        study.optimize(objective, n_trials=self.n_trials, show_progress_bar=False)

        logger.info("Best %s macro-F1 after tuning: %.4f | params: %s",
                    best_name, study.best_value, study.best_params)

        self.best_classifier_name = best_name
        self.best_classifier = self._instantiate_tuned_classifier(best_name, study.best_params)
        self.best_classifier.fit(X_train, y_train)
        self.artifacts.best_classifier_name = best_name
        self.artifacts.best_classifier_params = study.best_params

    def _instantiate_tuned_classifier(self, name: str, params: dict) -> Any:
        if name == "XGBoost":
            return XGBClassifier(
                random_state=self.random_state, n_jobs=-1, verbosity=0,
                eval_metric="mlogloss", **params,
            )
        if name == "LightGBM":
            return LGBMClassifier(random_state=self.random_state, n_jobs=-1, verbose=-1, **params)
        return RandomForestClassifier(random_state=self.random_state, n_jobs=-1, **params)

    # ------------------------------------------------------------- #
    # SHAP explainability (on the tuned regression model)
    # ------------------------------------------------------------- #
    def explain_best_regressor(self, data: dict, sample_size: int = 500) -> dict:
        if self.best_regressor is None:
            raise RuntimeError("tune_best_regressor() must run before explain_best_regressor().")

        logger.info("Computing SHAP TreeExplainer feature importances for %s ...",
                    self.best_regressor_name)

        X_test = data["X_test"]
        sample = X_test.sample(min(sample_size, len(X_test)), random_state=self.random_state)

        explainer = shap.TreeExplainer(self.best_regressor)
        shap_values = explainer.shap_values(sample)

        mean_abs_shap = np.abs(shap_values).mean(axis=0)
        importance = (
            pd.Series(mean_abs_shap, index=self.feature_columns)
            .sort_values(ascending=False)
        )

        importance_dict = importance.round(5).to_dict()
        self.artifacts.shap_feature_importance = importance_dict

        logger.info("Top 10 SHAP features:\n%s", importance.head(10).to_string())
        return importance_dict

    # ------------------------------------------------------------- #
    # Serialization
    # ------------------------------------------------------------- #
    def save_artifacts(self) -> None:
        if self.best_regressor is None or self.best_classifier is None:
            raise RuntimeError("Train and tune both models before saving artifacts.")

        joblib.dump(self.best_regressor, self.models_dir / "best_regressor.joblib")
        joblib.dump(self.best_classifier, self.models_dir / "best_classifier.joblib")
        joblib.dump(self.scaler, self.models_dir / "scaler.joblib")
        joblib.dump(self.class_label_encoder, self.models_dir / "class_label_encoder.joblib")
        if self.zone_encoder is not None:
            joblib.dump(self.zone_encoder, self.models_dir / "zone_encoder.joblib")

        metadata = {
            "best_regressor_name": self.artifacts.best_regressor_name,
            "best_classifier_name": self.artifacts.best_classifier_name,
            "feature_columns": self.artifacts.feature_columns,
            "class_thresholds": self.artifacts.class_thresholds,
            "class_labels": self.artifacts.class_labels,
            "regression_leaderboard": self.artifacts.regression_leaderboard,
            "classification_leaderboard": self.artifacts.classification_leaderboard,
            "best_regressor_params": self.artifacts.best_regressor_params,
            "best_classifier_params": self.artifacts.best_classifier_params,
            "shap_feature_importance": self.artifacts.shap_feature_importance,
            "has_zone_encoder": self.zone_encoder is not None,
        }
        with open(self.models_dir / "model_metadata.json", "w") as f:
            json.dump(metadata, f, indent=2, default=str)

        logger.info("Artifacts saved to: %s", self.models_dir)
        for p in sorted(self.models_dir.glob("*")):
            logger.info("  - %s", p.name)


# --------------------------------------------------------------------------- #
# CLI entry point
# --------------------------------------------------------------------------- #
def run(input_path: Path = DEFAULT_INPUT_PATH, n_trials: int = 25) -> ModelTrainer:
    logger.info("Loading engineered features from: %s", input_path)
    df = pd.read_parquet(input_path)

    trainer = ModelTrainer(n_trials=n_trials)
    data = trainer.prepare_data(df)

    reg_leaderboard = trainer.train_regressors(data)
    cls_leaderboard = trainer.train_classifiers(data)

    trainer.tune_best_regressor(data, reg_leaderboard)
    trainer.tune_best_classifier(data, cls_leaderboard)

    trainer.explain_best_regressor(data)
    trainer.save_artifacts()

    return trainer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Smart Parking prediction models.")
    parser.add_argument("--input", type=str, default=str(DEFAULT_INPUT_PATH))
    parser.add_argument("--n-trials", type=int, default=25, help="Optuna trials per task.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(input_path=Path(args.input), n_trials=args.n_trials)
"""
helpers.py
==========
General-purpose statistical and data-quality helper functions shared across
the Smart Parking Predictor project (EDA notebooks, visualization module,
feature engineering, and the Streamlit app).

Functions
---------
- run_anova_test(df, group_col, target_col)
- run_chi_square(df, col1, col2)
- calculate_missing_report(df)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("helpers")


# --------------------------------------------------------------------------- #
# Result containers
# --------------------------------------------------------------------------- #
@dataclass
class ANOVAResult:
    group_col: str
    target_col: str
    f_statistic: float
    p_value: float
    n_groups: int
    n_obs: int
    significant: bool
    alpha: float = 0.05

    def summary(self) -> str:
        verdict = "significant" if self.significant else "not significant"
        return (
            f"One-Way ANOVA — '{self.target_col}' across '{self.group_col}' "
            f"({self.n_groups} groups, n={self.n_obs}): "
            f"F={self.f_statistic:.4f}, p={self.p_value:.6f} -> {verdict} "
            f"at alpha={self.alpha}"
        )


@dataclass
class ChiSquareResult:
    col1: str
    col2: str
    chi2_statistic: float
    p_value: float
    dof: int
    n_obs: int
    significant: bool
    alpha: float = 0.05
    expected_freq: np.ndarray | None = None
    contingency_table: pd.DataFrame | None = None

    def summary(self) -> str:
        verdict = "significant" if self.significant else "not significant"
        return (
            f"Chi-Square test — '{self.col1}' vs '{self.col2}' "
            f"(dof={self.dof}, n={self.n_obs}): "
            f"chi2={self.chi2_statistic:.4f}, p={self.p_value:.6f} -> {verdict} "
            f"at alpha={self.alpha}"
        )


# --------------------------------------------------------------------------- #
# Statistical tests
# --------------------------------------------------------------------------- #
def run_anova_test(
    df: pd.DataFrame,
    group_col: str,
    target_col: str,
    alpha: float = 0.05,
    dropna: bool = True,
) -> ANOVAResult:
    """
    Perform a One-Way ANOVA to test whether the mean of `target_col` differs
    significantly across the categories of `group_col` (e.g. occupancy rate
    across parking zones).

    Parameters
    ----------
    df : pd.DataFrame
    group_col : str
        Categorical column defining the groups (e.g. 'zone').
    target_col : str
        Continuous numeric column being compared (e.g. 'occupancy_rate_percent').
    alpha : float
        Significance threshold (default 0.05).
    dropna : bool
        Whether to drop rows with NaN in either column before testing.

    Returns
    -------
    ANOVAResult
    """
    _validate_columns(df, [group_col, target_col])

    data = df[[group_col, target_col]]
    if dropna:
        data = data.dropna()

    groups = [
        g[target_col].values
        for _, g in data.groupby(group_col, observed=True)
        if len(g) > 0
    ]
    groups = [g for g in groups if len(g) > 1]  # scipy needs >=1 obs per group, prefer >1

    if len(groups) < 2:
        raise ValueError(
            f"Need at least 2 non-empty groups in '{group_col}' to run ANOVA; "
            f"found {len(groups)}."
        )

    f_stat, p_val = stats.f_oneway(*groups)
    result = ANOVAResult(
        group_col=group_col,
        target_col=target_col,
        f_statistic=float(f_stat),
        p_value=float(p_val),
        n_groups=len(groups),
        n_obs=len(data),
        significant=bool(p_val < alpha),
        alpha=alpha,
    )
    logger.info(result.summary())
    return result


def run_chi_square(
    df: pd.DataFrame,
    col1: str,
    col2: str,
    alpha: float = 0.05,
    dropna: bool = True,
) -> ChiSquareResult:
    """
    Perform a Chi-Square test of independence between two categorical
    columns (e.g. vehicle type vs. violation_reported).

    Parameters
    ----------
    df : pd.DataFrame
    col1, col2 : str
        Categorical columns to test for independence.
    alpha : float
        Significance threshold (default 0.05).
    dropna : bool
        Whether to drop rows with NaN in either column before testing.

    Returns
    -------
    ChiSquareResult
    """
    _validate_columns(df, [col1, col2])

    data = df[[col1, col2]]
    if dropna:
        data = data.dropna()

    contingency = pd.crosstab(data[col1], data[col2])
    if contingency.shape[0] < 2 or contingency.shape[1] < 2:
        raise ValueError(
            f"Contingency table for '{col1}' vs '{col2}' must have at least "
            f"2 categories in each dimension; got shape {contingency.shape}."
        )

    chi2, p_val, dof, expected = stats.chi2_contingency(contingency)
    result = ChiSquareResult(
        col1=col1,
        col2=col2,
        chi2_statistic=float(chi2),
        p_value=float(p_val),
        dof=int(dof),
        n_obs=int(contingency.values.sum()),
        significant=bool(p_val < alpha),
        alpha=alpha,
        expected_freq=expected,
        contingency_table=contingency,
    )
    logger.info(result.summary())
    return result


def calculate_missing_report(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build a clean summary table of missing values for any DataFrame.

    Returns
    -------
    pd.DataFrame with columns:
        - column
        - dtype
        - missing_count
        - missing_percent
        - non_missing_count
    Sorted descending by missing_percent.
    """
    total_rows = len(df)
    missing_count = df.isna().sum()
    missing_percent = (missing_count / total_rows * 100).round(2) if total_rows else 0.0

    report = pd.DataFrame(
        {
            "column": df.columns,
            "dtype": [str(dt) for dt in df.dtypes],
            "missing_count": missing_count.values,
            "missing_percent": missing_percent.values,
            "non_missing_count": (total_rows - missing_count.values),
        }
    ).sort_values("missing_percent", ascending=False).reset_index(drop=True)

    logger.info(
        "Missing value report generated for %d columns (%d total rows).",
        len(report), total_rows,
    )
    return report


# --------------------------------------------------------------------------- #
# Internal utilities
# --------------------------------------------------------------------------- #
def _validate_columns(df: pd.DataFrame, columns: list[str]) -> None:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"Column(s) not found in DataFrame: {missing}")
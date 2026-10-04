"""
visualize.py
============
Reusable, dark-themed, publication-ready Plotly charting functions for
exploring Smart Parking occupancy trends.

All functions accept a cleaned parking DataFrame (as produced by
`src/data/make_dataset.py`) and return a `plotly.graph_objects.Figure`,
so they can be reused directly inside notebooks, the Streamlit app, or
saved to static images.

Functions
---------
- plot_occupancy_distribution(df, target_col="occupancy_rate_percent")
- plot_hourly_weekly_trends(df, datetime_col="date_time", target_col="occupancy_rate_percent")
- plot_zone_heatmap(df, zone_col="zone", target_col="occupancy_rate_percent", datetime_col="date_time")
- plot_correlation_matrix(df, numeric_cols=None)
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.stats import gaussian_kde

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("visualize")

# --------------------------------------------------------------------------- #
# Shared dark theme
# --------------------------------------------------------------------------- #
DARK_BG = "#0E1117"
PANEL_BG = "#161B22"
GRID_COLOR = "#2A2F3A"
TEXT_COLOR = "#E6E6E6"
ACCENT = "#00C2FF"
ACCENT_2 = "#FF6B6B"
ACCENT_3 = "#7CE38B"
PALETTE = ["#00C2FF", "#FF6B6B", "#7CE38B", "#FFD166", "#C792EA", "#FF8FAB", "#4ECDC4"]

FONT = dict(family="Inter, Segoe UI, Helvetica, Arial, sans-serif", color=TEXT_COLOR, size=13)


def _apply_dark_layout(fig: go.Figure, title: str, height: int = 520) -> go.Figure:
    """Apply a consistent dark, publication-ready layout to any figure."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=18, color=TEXT_COLOR), x=0.02, xanchor="left"),
        paper_bgcolor=DARK_BG,
        plot_bgcolor=PANEL_BG,
        font=FONT,
        height=height,
        margin=dict(l=60, r=40, t=70, b=50),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            bordercolor=GRID_COLOR,
            borderwidth=1,
            font=dict(color=TEXT_COLOR),
        ),
        hoverlabel=dict(bgcolor=PANEL_BG, font=dict(color=TEXT_COLOR)),
    )
    fig.update_xaxes(showgrid=True, gridcolor=GRID_COLOR, zeroline=False, linecolor=GRID_COLOR)
    fig.update_yaxes(showgrid=True, gridcolor=GRID_COLOR, zeroline=False, linecolor=GRID_COLOR)
    return fig


def _validate_columns(df: pd.DataFrame, columns: list[str]) -> None:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"Column(s) not found in DataFrame: {missing}")


# --------------------------------------------------------------------------- #
# 1. Univariate distribution: histogram + KDE + boxplot
# --------------------------------------------------------------------------- #
def plot_occupancy_distribution(
    df: pd.DataFrame, target_col: str = "occupancy_rate_percent"
) -> go.Figure:
    """
    Univariate distribution of the target occupancy rate: histogram with
    an overlaid KDE curve on top, and a boxplot beneath for outlier/spread
    reference.
    """
    _validate_columns(df, [target_col])
    values = df[target_col].dropna().astype(float)

    fig = make_subplots(
        rows=2, cols=1,
        row_heights=[0.75, 0.25],
        shared_xaxes=True,
        vertical_spacing=0.04,
    )

    # Histogram
    fig.add_trace(
        go.Histogram(
            x=values,
            nbinsx=40,
            histnorm="probability density",
            name="Distribution",
            marker=dict(color=ACCENT, line=dict(color=DARK_BG, width=0.5)),
            opacity=0.75,
        ),
        row=1, col=1,
    )

    # KDE overlay
    if values.nunique() > 1:
        kde = gaussian_kde(values)
        x_grid = np.linspace(values.min(), values.max(), 300)
        fig.add_trace(
            go.Scatter(
                x=x_grid, y=kde(x_grid),
                mode="lines", name="KDE",
                line=dict(color=ACCENT_2, width=2.5),
            ),
            row=1, col=1,
        )

    # Boxplot
    fig.add_trace(
        go.Box(
            x=values, name="Spread",
            marker=dict(color=ACCENT_3),
            line=dict(color=ACCENT_3),
            boxmean="sd",
        ),
        row=2, col=1,
    )

    fig.update_xaxes(title_text=target_col, row=2, col=1)
    fig.update_yaxes(title_text="Density", row=1, col=1)
    fig.update_yaxes(showticklabels=False, row=2, col=1)

    _apply_dark_layout(fig, f"Distribution of {target_col}", height=560)
    fig.update_layout(showlegend=True, bargap=0.02)
    return fig


# --------------------------------------------------------------------------- #
# 2. Hourly & weekly trends: peak vs off-peak, weekday vs weekend
# --------------------------------------------------------------------------- #
def plot_hourly_weekly_trends(
    df: pd.DataFrame,
    datetime_col: str = "date_time",
    target_col: str = "occupancy_rate_percent",
) -> go.Figure:
    """
    Two-panel time breakdown:
      - Left: average occupancy by hour-of-day, split weekday vs weekend.
      - Right: average occupancy by day-of-week.
    Peak hours (top quartile) are highlighted with markers.
    """
    _validate_columns(df, [datetime_col, target_col])

    data = df[[datetime_col, target_col]].dropna().copy()
    data[datetime_col] = pd.to_datetime(data[datetime_col])
    data["hour"] = data[datetime_col].dt.hour
    data["dow"] = data[datetime_col].dt.dayofweek  # 0=Mon ... 6=Sun
    data["is_weekend"] = data["dow"].isin([5, 6])

    hourly = (
        data.groupby(["hour", "is_weekend"], observed=True)[target_col]
        .mean()
        .reset_index()
    )

    dow_labels = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    weekly = data.groupby("dow", observed=True)[target_col].mean().reindex(range(7))

    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=("Avg Occupancy by Hour of Day", "Avg Occupancy by Day of Week"),
        column_widths=[0.6, 0.4],
    )

    for is_weekend, label, color in [(False, "Weekday", ACCENT), (True, "Weekend", ACCENT_2)]:
        subset = hourly[hourly["is_weekend"] == is_weekend].sort_values("hour")
        if subset.empty:
            continue
        # Highlight peak hour (top quartile) with larger markers
        threshold = subset[target_col].quantile(0.75)
        marker_sizes = np.where(subset[target_col] >= threshold, 11, 6)
        fig.add_trace(
            go.Scatter(
                x=subset["hour"], y=subset[target_col],
                mode="lines+markers", name=label,
                line=dict(color=color, width=2.5),
                marker=dict(size=marker_sizes, color=color, line=dict(color=DARK_BG, width=1)),
            ),
            row=1, col=1,
        )

    fig.add_trace(
        go.Bar(
            x=dow_labels, y=weekly.values,
            marker=dict(
                color=[ACCENT_2 if i >= 5 else ACCENT for i in range(7)],
                line=dict(color=DARK_BG, width=0.5),
            ),
            name="Day of Week Avg",
            showlegend=False,
        ),
        row=1, col=2,
    )

    fig.update_xaxes(title_text="Hour of Day (0-23)", dtick=2, row=1, col=1)
    fig.update_yaxes(title_text=f"Avg {target_col}", row=1, col=1)
    fig.update_xaxes(title_text="Day of Week", row=1, col=2)
    fig.update_yaxes(title_text=f"Avg {target_col}", row=1, col=2)

    _apply_dark_layout(fig, "Hourly & Weekly Occupancy Trends", height=480)
    for annotation in fig["layout"]["annotations"]:
        annotation["font"] = dict(color=TEXT_COLOR, size=14)
    return fig


# --------------------------------------------------------------------------- #
# 3. Zone heatmap: spatial occupancy + bivariate correlation across zones
# --------------------------------------------------------------------------- #
def plot_zone_heatmap(
    df: pd.DataFrame,
    zone_col: str = "zone",
    target_col: str = "occupancy_rate_percent",
    datetime_col: str = "date_time",
) -> go.Figure:
    """
    Two-panel heatmap:
      - Left: spatial heatmap of average occupancy per zone, by hour of day.
      - Right: bivariate correlation of hourly-mean occupancy time-series
        between zones (i.e. do zones rise/fall together?).
    """
    _validate_columns(df, [zone_col, target_col, datetime_col])

    data = df[[zone_col, target_col, datetime_col]].dropna().copy()
    data[datetime_col] = pd.to_datetime(data[datetime_col])
    data["hour"] = data[datetime_col].dt.hour

    # Spatial: zone x hour average occupancy
    pivot = data.pivot_table(
        index=zone_col, columns="hour", values=target_col, aggfunc="mean", observed=True
    ).sort_index()

    # Bivariate: correlation of zones' hourly occupancy profiles
    zone_corr = pivot.T.corr()

    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=("Zone Occupancy by Hour (%)", "Inter-Zone Correlation"),
        column_widths=[0.55, 0.45],
    )

    fig.add_trace(
        go.Heatmap(
            z=pivot.values, x=pivot.columns, y=pivot.index.astype(str),
            colorscale="Viridis",
            colorbar=dict(title="Occ. %", x=0.44, thickness=14),
            hovertemplate="Zone: %{y}<br>Hour: %{x}<br>Avg Occ: %{z:.1f}%<extra></extra>",
        ),
        row=1, col=1,
    )

    fig.add_trace(
        go.Heatmap(
            z=zone_corr.values, x=zone_corr.columns.astype(str), y=zone_corr.index.astype(str),
            colorscale="RdBu", zmid=0, zmin=-1, zmax=1,
            colorbar=dict(title="r", x=1.0, thickness=14),
            hovertemplate="%{y} vs %{x}<br>r = %{z:.2f}<extra></extra>",
        ),
        row=1, col=2,
    )

    fig.update_xaxes(title_text="Hour of Day", row=1, col=1)
    fig.update_yaxes(title_text="Zone", row=1, col=1)
    fig.update_xaxes(title_text="Zone", row=1, col=2)
    fig.update_yaxes(title_text="Zone", row=1, col=2)

    _apply_dark_layout(fig, "Zone-Level Occupancy Heatmap", height=520)
    for annotation in fig["layout"]["annotations"]:
        annotation["font"] = dict(color=TEXT_COLOR, size=14)
    return fig


# --------------------------------------------------------------------------- #
# 4. Correlation matrix: Pearson & Spearman side by side
# --------------------------------------------------------------------------- #
def plot_correlation_matrix(
    df: pd.DataFrame, numeric_cols: list[str] | None = None
) -> go.Figure:
    """
    Side-by-side Pearson and Spearman correlation heatmaps for the given
    numeric columns (defaults to all numeric columns in `df`).
    """
    if numeric_cols is None:
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    _validate_columns(df, numeric_cols)

    if len(numeric_cols) < 2:
        raise ValueError("Need at least 2 numeric columns to compute a correlation matrix.")

    data = df[numeric_cols].dropna()
    pearson_corr = data.corr(method="pearson")
    spearman_corr = data.corr(method="spearman")

    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=("Pearson Correlation", "Spearman Correlation"),
    )

    for i, (corr, colorbar_x) in enumerate(
        [(pearson_corr, 0.44), (spearman_corr, 1.0)], start=1
    ):
        fig.add_trace(
            go.Heatmap(
                z=corr.values, x=corr.columns, y=corr.columns,
                colorscale="RdBu", zmid=0, zmin=-1, zmax=1,
                text=np.round(corr.values, 2),
                texttemplate="%{text}",
                textfont=dict(size=10, color=TEXT_COLOR),
                colorbar=dict(title="r", x=colorbar_x, thickness=14),
                hovertemplate="%{y} vs %{x}<br>r = %{z:.3f}<extra></extra>",
            ),
            row=1, col=i,
        )

    fig.update_xaxes(tickangle=45)
    _apply_dark_layout(fig, "Feature Correlation Matrix", height=560)
    for annotation in fig["layout"]["annotations"]:
        annotation["font"] = dict(color=TEXT_COLOR, size=14)
    return fig
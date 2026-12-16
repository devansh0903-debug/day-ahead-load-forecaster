"""Forecasting data loaders, leak-free feature builder, and inference helpers."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# Anchor all project paths to the repository root regardless of launch CWD.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEMAND_PATH = PROJECT_ROOT / "data" / "processed" / "mp_hourly_demand.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "improved_gradient_boosting_model.pkl"
COMPARISON_PATH = PROJECT_ROOT / "reports" / "three_model_comparison.csv"
HORIZON_EVAL_PATH = PROJECT_ROOT / "reports" / "improved_horizon_evaluation.csv"

# Exact 11 features and order expected by models/improved_gradient_boosting_model.pkl.
MODEL_FEATURES = [
    "demand_at_t",
    "demand_at_t_minus_24",
    "demand_at_t_minus_48",
    "demand_at_t_minus_168",
    "rolling_mean_24_at_t",
    "target_hour",
    "target_day_of_week",
    "target_month",
    "target_is_weekend",
    "horizon",
    "demand_same_hour_previous_day",
]

TEST_START_ORIGIN = pd.Timestamp("2025-05-27 09:00:00")


def load_demand_data() -> pd.DataFrame:
    """Load verified Madhya Pradesh hourly demand data sorted chronologically."""
    if not DEMAND_PATH.exists():
        raise FileNotFoundError(f"Demand dataset not found at {DEMAND_PATH}")

    df = pd.read_csv(DEMAND_PATH, parse_dates=["timestamp"])
    required = {"timestamp", "demand_mw"}
    missing_cols = required - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing required columns in demand dataset: {sorted(missing_cols)}")

    df = df.dropna(subset=["timestamp", "demand_mw"]).sort_values("timestamp").reset_index(drop=True)
    if df.empty:
        raise ValueError("Demand dataset is empty after dropping missing values.")

    return df


def load_model() -> Any:
    """Load the pre-trained Improved Gradient Boosting Regressor without retraining."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Trained model not found at {MODEL_PATH}")

    with MODEL_PATH.open("rb") as f:
        model = pickle.load(f)

    expected = list(getattr(model, "feature_names_in_", MODEL_FEATURES))
    if expected != MODEL_FEATURES:
        raise ValueError(
            f"Model feature order mismatch. Expected {MODEL_FEATURES}, found {expected}."
        )
    return model


def load_evaluation_reports() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load overall three-model comparison and horizon-wise evaluation CSV reports."""
    if not COMPARISON_PATH.exists():
        raise FileNotFoundError(f"Comparison report not found at {COMPARISON_PATH}")
    if not HORIZON_EVAL_PATH.exists():
        raise FileNotFoundError(f"Horizon evaluation report not found at {HORIZON_EVAL_PATH}")

    comparison_df = pd.read_csv(COMPARISON_PATH)
    horizon_df = pd.read_csv(HORIZON_EVAL_PATH)
    return comparison_df, horizon_df


def get_valid_origin_bounds(demand_df: pd.DataFrame) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Return earliest and latest valid forecast origins requiring 168h prior history."""
    min_ts = demand_df["timestamp"].min()
    max_ts = demand_df["timestamp"].max()
    earliest_origin = min_ts + pd.Timedelta(hours=168)
    if earliest_origin > max_ts:
        raise ValueError("Dataset spans fewer than 168 hours; cannot construct lag features.")
    return earliest_origin, max_ts


def classify_origin_mode(forecast_origin: pd.Timestamp, latest_data_ts: pd.Timestamp) -> tuple[str, str]:
    """Classify the selected forecast origin for clear UI labeling."""
    if forecast_origin == latest_data_ts:
        return (
            "Latest Historical-Origin Forecast",
            f"Issued from the final timestamp in the historical dataset ({latest_data_ts:%Y-%m-%d %H:%M}). "
            "Target hours fall beyond the dataset, so actual demand is unavailable.",
        )
    if forecast_origin >= TEST_START_ORIGIN:
        return (
            "Historical Backtest (Unseen Test Period)",
            "Origin belongs to the chronological holdout test split (2025-05-27 09:00 onward). "
            "Available actual demand is shown strictly for post-hoc comparison and is never used as a model input.",
        )
    return (
        "Historical Backtest (Training Period)",
        "Origin falls within the model's training window (prior to 2025-05-27 09:00). "
        "Shown for historical exploration only.",
    )


def build_origin_features(demand_df: pd.DataFrame, forecast_origin: pd.Timestamp) -> pd.DataFrame:
    """Construct the exact 11 leak-free features for horizons 1..24 from origin T."""
    origin = pd.Timestamp(forecast_origin)
    earliest_origin, latest_ts = get_valid_origin_bounds(demand_df)
    if origin < earliest_origin or origin > latest_ts:
        raise ValueError(
            f"Forecast origin {origin} must fall between {earliest_origin} and {latest_ts}."
        )

    demand_series = demand_df.set_index("timestamp")["demand_mw"]
    if demand_series.index.has_duplicates:
        raise ValueError("Demand dataset contains duplicate timestamps.")

    # Verify origin and all historical lookbacks exist with valid values.
    required_origin_ts = [
        origin,
        origin - pd.Timedelta(hours=24),
        origin - pd.Timedelta(hours=48),
        origin - pd.Timedelta(hours=168),
    ]
    rolling_window_ts = pd.date_range(
        start=origin - pd.Timedelta(hours=23),
        end=origin,
        freq="h",
    )

    horizons = np.arange(1, 25, dtype=int)
    target_timestamps = pd.DatetimeIndex([origin + pd.Timedelta(hours=int(h)) for h in horizons])
    prev_day_timestamps = target_timestamps - pd.Timedelta(hours=24)

    # Strict no-future-data invariant: every lookup timestamp must be <= forecast origin.
    assert (prev_day_timestamps <= origin).all(), "Data leakage detected: previous-day timestamp exceeds origin."

    all_needed_ts = pd.Index(required_origin_ts).union(rolling_window_ts).union(prev_day_timestamps)
    missing_ts = all_needed_ts.difference(demand_series.index)
    if len(missing_ts) > 0:
        raise ValueError(
            f"Cannot build complete historical features for origin {origin}: "
            f"{len(missing_ts)} required historical hour(s) missing (e.g., {missing_ts[0]})."
        )

    if demand_series.loc[all_needed_ts].isna().any():
        raise ValueError(f"Missing demand values detected in historical window for origin {origin}.")

    demand_at_t = float(demand_series.loc[origin])
    demand_at_t_minus_24 = float(demand_series.loc[origin - pd.Timedelta(hours=24)])
    demand_at_t_minus_48 = float(demand_series.loc[origin - pd.Timedelta(hours=48)])
    demand_at_t_minus_168 = float(demand_series.loc[origin - pd.Timedelta(hours=168)])
    rolling_mean_24_at_t = float(demand_series.loc[rolling_window_ts].mean())

    target_dow = target_timestamps.day_of_week.to_numpy(dtype=int)
    features_df = pd.DataFrame(
        {
            "forecast_origin": origin,
            "target_timestamp": target_timestamps,
            "demand_at_t": demand_at_t,
            "demand_at_t_minus_24": demand_at_t_minus_24,
            "demand_at_t_minus_48": demand_at_t_minus_48,
            "demand_at_t_minus_168": demand_at_t_minus_168,
            "rolling_mean_24_at_t": rolling_mean_24_at_t,
            "target_hour": target_timestamps.hour.to_numpy(dtype=int),
            "target_day_of_week": target_dow,
            "target_month": target_timestamps.month.to_numpy(dtype=int),
            "target_is_weekend": (target_dow >= 5).astype(int),
            "horizon": horizons,
            "demand_same_hour_previous_day": demand_series.loc[prev_day_timestamps].to_numpy(dtype=float),
        }
    )

    if features_df[MODEL_FEATURES].isna().any().any():
        raise ValueError("Missing values encountered in constructed model features.")

    return features_df


def generate_24h_forecast(
    demand_df: pd.DataFrame,
    model: Any,
    forecast_origin: pd.Timestamp,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate 24 hourly predictions from origin T without leaking future demand."""
    features_df = build_origin_features(demand_df, forecast_origin)
    X = features_df[MODEL_FEATURES]

    if list(X.columns) != list(model.feature_names_in_):
        raise ValueError("Feature column order does not match trained model feature_names_in_.")

    predicted_mw = model.predict(X)

    # Attach actuals only for post-hoc visual comparison where historical ground truth exists.
    demand_lookup = demand_df.set_index("timestamp")["demand_mw"]
    actual_mw = features_df["target_timestamp"].map(demand_lookup)

    forecast_df = pd.DataFrame(
        {
            "forecast_origin": features_df["forecast_origin"],
            "target_timestamp": features_df["target_timestamp"],
            "horizon": features_df["horizon"],
            "predicted_demand_mw": predicted_mw,
            "baseline_same_hour_prev_day_mw": features_df["demand_same_hour_previous_day"],
            "actual_demand_mw": actual_mw,
        }
    )
    return forecast_df, features_df


def compute_forecast_insights(forecast_df: pd.DataFrame) -> dict[str, Any]:
    """Compute summary metrics and peak/trough timestamps for a 24-hour forecast."""
    peak_idx = int(forecast_df["predicted_demand_mw"].idxmax())
    min_idx = int(forecast_df["predicted_demand_mw"].idxmin())

    peak_row = forecast_df.loc[peak_idx]
    min_row = forecast_df.loc[min_idx]

    valid_actuals = forecast_df["actual_demand_mw"].notna()
    actual_count = int(valid_actuals.sum())
    backtest_mae = None
    if actual_count > 0:
        backtest_mae = float(
            np.mean(
                np.abs(
                    forecast_df.loc[valid_actuals, "actual_demand_mw"]
                    - forecast_df.loc[valid_actuals, "predicted_demand_mw"]
                )
            )
        )

    return {
        "max_mw": float(peak_row["predicted_demand_mw"]),
        "peak_timestamp": pd.Timestamp(peak_row["target_timestamp"]),
        "peak_horizon": int(peak_row["horizon"]),
        "min_mw": float(min_row["predicted_demand_mw"]),
        "min_timestamp": pd.Timestamp(min_row["target_timestamp"]),
        "min_horizon": int(min_row["horizon"]),
        "avg_mw": float(forecast_df["predicted_demand_mw"].mean()),
        "available_actual_hours": actual_count,
        "backtest_mae_mw": backtest_mae,
    }

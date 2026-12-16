"""Streamlit dashboard for Madhya Pradesh Day-Ahead Electricity Load Forecasting."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# Ensure sibling modules inside dashboard/ import reliably from any launch directory.
DASHBOARD_DIR = Path(__file__).resolve().parent
if str(DASHBOARD_DIR) not in sys.path:
    sys.path.insert(0, str(DASHBOARD_DIR))

from charts import (  # noqa: E402
    build_24h_forecast_chart,
    build_historical_trend_chart,
    build_horizon_error_chart,
    build_model_comparison_charts,
)
from forecasting import (  # noqa: E402
    MODEL_FEATURES,
    classify_origin_mode,
    compute_forecast_insights,
    generate_24h_forecast,
    get_valid_origin_bounds,
    load_demand_data,
    load_evaluation_reports,
    load_model,
)

st.set_page_config(
    page_title="MP Day-Ahead Load Forecaster",
    page_icon="⚡",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def cached_demand_data() -> pd.DataFrame:
    return load_demand_data()


@st.cache_resource(show_spinner=False)
def cached_model():
    return load_model()


@st.cache_data(show_spinner=False)
def cached_reports() -> tuple[pd.DataFrame, pd.DataFrame]:
    return load_evaluation_reports()


def render_overview_tab(
    demand_df: pd.DataFrame,
    comparison_df: pd.DataFrame,
    earliest_origin: pd.Timestamp,
    latest_ts: pd.Timestamp,
) -> None:
    """Render the Overview tab with project context, dataset coverage, and model details."""
    st.subheader("Project Overview")
    st.markdown(
        """
        **Day-Ahead Electricity Load Forecasting Using Machine Learning** predicts the next **24 hourly electricity demand values (in MW)**
        for **Madhya Pradesh (MP)** from a single common forecast origin $T$.

        - **Geographic Focus:** Madhya Pradesh (records for Maharashtra and non-data disclaimers were excluded during Module 1).
        - **Data Source:** India Climate and Energy Dashboard (**ICED**), **NITI Aayog** (`2023`–`2025` hourly demand met in MW).
        - **Forecasting Paradigm:** Single-origin 24-hour multi-horizon forecasting ($T+1$ through $T+24$), built strictly without future data leakage.
        """
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Hourly Observations", f"{len(demand_df):,}")
    col2.metric("Dataset Start", f"{demand_df['timestamp'].min():%Y-%m-%d %H:%M}")
    col3.metric("Latest Actual Demand", f"{latest_ts:%Y-%m-%d %H:%M}")
    col4.metric("Valid Forecast Origins", f"{earliest_origin:%Y-%m-%d} → {latest_ts:%Y-%m-%d}")

    st.divider()

    imp_row = comparison_df.loc[comparison_df["model"] == "Improved Gradient Boosting"].iloc[0]
    base_row = comparison_df.loc[comparison_df["model"] == "Same-Hour-Previous-Day Baseline"].iloc[0]

    left, right = st.columns([1.15, 1])
    with left:
        st.markdown("#### Selected Production Model")
        st.markdown(
            f"""
            - **Model:** `sklearn.ensemble.GradientBoostingRegressor` (`models/improved_gradient_boosting_model.pkl`)
            - **Training Split:** `20,866` chronological origins (`500,784` rows, `2023-01-08 00:00` to `2025-05-26 09:00`), purged so no training target crosses the test boundary.
            - **Holdout Test Split:** `5,223` unseen chronological origins (`125,352` rows, `2025-05-27 09:00` to `2025-12-30 23:00`).
            - **Test Accuracy:** **{imp_row['mae_mw']:.2f} MW** MAE | **{imp_row['rmse_mw']:.2f} MW** RMSE | **{imp_row['mape_pct']:.2f}%** MAPE
              *(outperforms the Same-Hour-Previous-Day baseline at `{base_row['mae_mw']:.2f} MW` MAE / `{base_row['mape_pct']:.2f}%` MAPE)*.
            """
        )

    with right:
        st.markdown("#### Exact 11 Model Input Features (in Training Order)")
        feature_table = pd.DataFrame(
            {
                "Order": range(1, len(MODEL_FEATURES) + 1),
                "Feature Name": MODEL_FEATURES,
                "Source Window": [
                    "Origin T",
                    "Origin T - 24h",
                    "Origin T - 48h",
                    "Origin T - 168h",
                    "Mean [T - 23h .. T]",
                    "Target (T + h)",
                    "Target (T + h)",
                    "Target (T + h)",
                    "Target (T + h)",
                    "1 .. 24 hours",
                    "Target - 24h (<= T)",
                ],
            }
        )
        st.dataframe(feature_table, width="stretch", hide_index=True)


def render_forecast_tab(
    demand_df: pd.DataFrame,
    model,
    forecast_origin: pd.Timestamp,
    latest_ts: pd.Timestamp,
) -> None:
    """Render the Next 24-Hour Forecast and Forecast Insights tab."""
    mode_label, mode_description = classify_origin_mode(forecast_origin, latest_ts)

    if forecast_origin == latest_ts:
        st.info(f"**{mode_label}** — {mode_description}")
    else:
        st.warning(f"**{mode_label}** — {mode_description}")

    try:
        forecast_df, features_df = generate_24h_forecast(demand_df, model, forecast_origin)
    except ValueError as exc:
        st.error(f"Could not generate 24-hour forecast: {exc}")
        return

    insights = compute_forecast_insights(forecast_df)

    st.subheader("Forecast Insights (Next 24 Horizons)")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Predicted Peak Demand",
        f"{insights['max_mw']:,.2f} MW",
        help=f"Horizon +{insights['peak_horizon']}h at {insights['peak_timestamp']:%Y-%m-%d %H:%M}",
    )
    c2.metric(
        "Expected Peak Hour",
        f"{insights['peak_timestamp']:%H:%M}",
        delta=f"{insights['peak_timestamp']:%Y-%m-%d} (+{insights['peak_horizon']}h)",
    )
    c3.metric(
        "Predicted Minimum Demand",
        f"{insights['min_mw']:,.2f} MW",
        delta=f"Hour {insights['min_timestamp']:%H:%M} (+{insights['min_horizon']}h)",
        delta_color="off",
    )
    c4.metric(
        "Predicted Average Demand",
        f"{insights['avg_mw']:,.2f} MW",
    )

    if insights["available_actual_hours"] == 0:
        st.caption(
            f"Note: Target timestamps (`{forecast_df['target_timestamp'].min():%Y-%m-%d %H:%M}` to "
            f"`{forecast_df['target_timestamp'].max():%Y-%m-%d %H:%M}`) fall after the dataset's final actual record "
            f"(`{latest_ts:%Y-%m-%d %H:%M}`), so actual demand is unavailable and not plotted."
        )
    elif insights["backtest_mae_mw"] is not None:
        st.caption(
            f"Post-hoc backtest check ({insights['available_actual_hours']}/24 actual hours available in dataset): "
            f"MAE for this origin = **{insights['backtest_mae_mw']:,.2f} MW**."
        )

    fig = build_24h_forecast_chart(forecast_df, forecast_origin, mode_label)
    st.plotly_chart(fig, width="stretch")

    with st.expander("View 24-Hour Forecast Table (MW)", expanded=True):
        display_df = forecast_df.copy()
        display_df["forecast_origin"] = display_df["forecast_origin"].dt.strftime("%Y-%m-%d %H:%M")
        display_df["target_timestamp"] = display_df["target_timestamp"].dt.strftime("%Y-%m-%d %H:%M")
        display_df = display_df.rename(
            columns={
                "forecast_origin": "Forecast Origin",
                "target_timestamp": "Target Timestamp",
                "horizon": "Horizon (h)",
                "predicted_demand_mw": "Predicted Demand (MW)",
                "baseline_same_hour_prev_day_mw": "Previous-Day Baseline (MW)",
                "actual_demand_mw": "Actual Demand (MW)",
            }
        )
        st.dataframe(
            display_df.style.format(
                {
                    "Predicted Demand (MW)": "{:,.2f}",
                    "Previous-Day Baseline (MW)": "{:,.2f}",
                    "Actual Demand (MW)": lambda x: "Unavailable" if pd.isna(x) else f"{x:,.2f}",
                }
            ),
            width="stretch",
            hide_index=True,
        )

    with st.expander("Inspect Exact 11 Model Input Features (Leak-Free Verification)"):
        st.caption(
            f"All 11 features passed to `improved_gradient_boosting_model.pkl` in exact order for origin `{forecast_origin:%Y-%m-%d %H:%M}`:"
        )
        st.dataframe(features_df[MODEL_FEATURES].round(2), width="stretch", hide_index=True)


def render_historical_tab(demand_df: pd.DataFrame) -> None:
    """Render the Historical Demand exploration tab."""
    st.subheader("Historical Electricity Demand — Madhya Pradesh (2023–2025)")

    min_date = demand_df["timestamp"].min().date()
    max_date = demand_df["timestamp"].max().date()

    ctrl1, ctrl2 = st.columns([2, 1])
    with ctrl1:
        selected_dates = st.date_input(
            "Select Date Range",
            value=(pd.Timestamp("2025-01-01").date(), max_date),
            min_value=min_date,
            max_value=max_date,
        )
    with ctrl2:
        granularity = st.radio(
            "Trend Granularity",
            options=["Daily Summary (Mean / Peak / Min)", "Hourly Demand"],
            horizontal=True,
        )

    if not isinstance(selected_dates, tuple) or len(selected_dates) != 2:
        st.warning("Please select both a start date and an end date to display historical trends.")
        return

    start_date, end_date = selected_dates
    if start_date > end_date:
        st.error("Start date must be on or before end date.")
        return

    mask = (demand_df["timestamp"].dt.date >= start_date) & (demand_df["timestamp"].dt.date <= end_date)
    filtered_df = demand_df.loc[mask]
    if filtered_df.empty:
        st.warning("No historical records found in the selected date range.")
        return

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Records in Range", f"{len(filtered_df):,}")
    k2.metric("Average Demand", f"{filtered_df['demand_mw'].mean():,.2f} MW")
    k3.metric("Maximum Demand", f"{filtered_df['demand_mw'].max():,.2f} MW")
    k4.metric("Minimum Demand", f"{filtered_df['demand_mw'].min():,.2f} MW")

    fig = build_historical_trend_chart(filtered_df, granularity)
    st.plotly_chart(fig, width="stretch")


def render_performance_tab(comparison_df: pd.DataFrame, horizon_df: pd.DataFrame) -> None:
    """Render the Model Performance comparison and horizon-wise charts tab."""
    st.subheader("Model Performance Comparison (125,352 Holdout Test Rows)")
    st.markdown(
        "Evaluated across **5,223 unseen chronological forecast origins** (`2025-05-27 09:00` to `2025-12-30 23:00`) "
        "after purging the 23 boundary-crossing training origins."
    )

    display_comp = comparison_df.rename(
        columns={
            "model": "Model",
            "num_features": "Features",
            "test_rows": "Test Rows",
            "training_time_sec": "Training Time (s)",
            "mae_mw": "MAE (MW)",
            "rmse_mw": "RMSE (MW)",
            "mape_pct": "MAPE (%)",
        }
    )
    st.dataframe(
        display_comp.style.format(
            {
                "Test Rows": "{:,}",
                "Training Time (s)": "{:.2f}",
                "MAE (MW)": "{:.2f}",
                "RMSE (MW)": "{:.2f}",
                "MAPE (%)": "{:.2f}%",
            }
        ),
        width="stretch",
        hide_index=True,
    )

    comp_fig = build_model_comparison_charts(comparison_df)
    st.plotly_chart(comp_fig, width="stretch")

    st.divider()
    st.markdown("#### Horizon-Wise Performance (1 to 24 Hours Ahead)")
    metric_choice = st.selectbox(
        "Select Evaluation Metric",
        options=["MAE (MW)", "RMSE (MW)", "MAPE (%)"],
        index=0,
    )
    horizon_fig = build_horizon_error_chart(horizon_df, metric_choice)
    st.plotly_chart(horizon_fig, width="stretch")


def main() -> None:
    st.title("⚡ Day-Ahead Electricity Load Forecasting — Madhya Pradesh")
    st.caption("Powered by ICED (NITI Aayog) hourly demand data & Improved Gradient Boosting Regressor")

    try:
        demand_df = cached_demand_data()
        model = cached_model()
        comparison_df, horizon_df = cached_reports()
        earliest_origin, latest_ts = get_valid_origin_bounds(demand_df)
    except Exception as exc:
        st.error(f"Dashboard initialization failed: {exc}")
        st.stop()

    st.warning(
        f"**Historical Dataset Notice:** The dataset covers **`{demand_df['timestamp'].min():%Y-%m-%d %H:%M}`** "
        f"through **`{latest_ts:%Y-%m-%d %H:%M}`** (latest available actual demand timestamp). "
        "Predictions issued from `2025-12-31 23:00:00` represent a **historical-origin forecast** for `2026-01-01`, "
        "not a live or current real-time feed."
    )

    with st.sidebar:
        st.header("Forecast Origin Controls")
        forecast_mode = st.radio(
            "Select Forecast Mode",
            options=[
                "Latest Historical-Origin Forecast (2025-12-31 23:00)",
                "Historical Backtest (Custom Origin)",
            ],
            index=0,
        )

        if forecast_mode.startswith("Latest"):
            forecast_origin = latest_ts
            st.success(f"Origin locked to latest available data: `{forecast_origin:%Y-%m-%d %H:%M}`")
        else:
            default_backtest = pd.Timestamp("2025-10-15 23:00:00")
            selected_date = st.date_input(
                "Forecast Origin Date",
                value=default_backtest.date(),
                min_value=earliest_origin.date(),
                max_value=latest_ts.date(),
            )
            selected_hour = st.slider("Forecast Origin Hour (0–23)", min_value=0, max_value=23, value=23)
            forecast_origin = pd.Timestamp(selected_date) + pd.Timedelta(hours=int(selected_hour))

            if forecast_origin < earliest_origin or forecast_origin > latest_ts:
                st.error(f"Origin must be between `{earliest_origin:%Y-%m-%d %H:%M}` and `{latest_ts:%Y-%m-%d %H:%M}`.")

        st.divider()
        st.markdown("**Data & Model Summary**")
        st.caption(
            f"- Region: Madhya Pradesh\n"
            f"- Source: ICED, NITI Aayog\n"
            f"- Latest Actual: `{latest_ts:%Y-%m-%d %H:%M}`\n"
            f"- Model: Improved GBR (`11` features)"
        )

    tab_overview, tab_forecast, tab_history, tab_perf = st.tabs(
        [
            "Overview",
            "Next 24-Hour Forecast & Insights",
            "Historical Demand",
            "Model Performance",
        ]
    )

    with tab_overview:
        render_overview_tab(demand_df, comparison_df, earliest_origin, latest_ts)

    with tab_forecast:
        render_forecast_tab(demand_df, model, forecast_origin, latest_ts)

    with tab_history:
        render_historical_tab(demand_df)

    with tab_perf:
        render_performance_tab(comparison_df, horizon_df)


if __name__ == "__main__":
    main()

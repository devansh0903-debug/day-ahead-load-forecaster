"""Interactive Plotly chart builders for the Madhya Pradesh load forecasting dashboard."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

COLOR_GBR = "#1b7837"
COLOR_ORIG_GBR = "#d95f02"
COLOR_BASELINE = "#2b83ba"
COLOR_ACTUAL = "#1f2937"
COLOR_PEAK = "#d62728"


def build_24h_forecast_chart(
    forecast_df: pd.DataFrame,
    forecast_origin: pd.Timestamp,
    mode_label: str,
) -> go.Figure:
    """Create interactive 24-hour forecast line chart highlighting the expected peak hour."""
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=forecast_df["target_timestamp"],
            y=forecast_df["predicted_demand_mw"],
            mode="lines+markers",
            name="Improved GBR Prediction (MW)",
            line=dict(color=COLOR_GBR, width=3),
            marker=dict(size=7),
            hovertemplate="<b>%{x|%Y-%m-%d %H:%M}</b><br>Predicted: %{y:,.2f} MW<extra></extra>",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=forecast_df["target_timestamp"],
            y=forecast_df["baseline_same_hour_prev_day_mw"],
            mode="lines",
            name="Same-Hour Previous-Day Baseline (MW)",
            line=dict(color=COLOR_BASELINE, width=2, dash="dash"),
            hovertemplate="<b>%{x|%Y-%m-%d %H:%M}</b><br>Previous-Day Baseline: %{y:,.2f} MW<extra></extra>",
        )
    )

    has_actuals = forecast_df["actual_demand_mw"].notna().any()
    if has_actuals:
        actual_sub = forecast_df.dropna(subset=["actual_demand_mw"])
        fig.add_trace(
            go.Scatter(
                x=actual_sub["target_timestamp"],
                y=actual_sub["actual_demand_mw"],
                mode="lines+markers",
                name="Actual Demand (Post-Hoc Comparison)",
                line=dict(color=COLOR_ACTUAL, width=2, dash="dot"),
                marker=dict(size=5),
                hovertemplate="<b>%{x|%Y-%m-%d %H:%M}</b><br>Actual: %{y:,.2f} MW<extra></extra>",
            )
        )

    peak_idx = int(forecast_df["predicted_demand_mw"].idxmax())
    peak_ts = forecast_df.loc[peak_idx, "target_timestamp"]
    peak_val = float(forecast_df.loc[peak_idx, "predicted_demand_mw"])

    fig.add_trace(
        go.Scatter(
            x=[peak_ts],
            y=[peak_val],
            mode="markers+text",
            name="Expected Peak Hour",
            marker=dict(color=COLOR_PEAK, size=14, symbol="star"),
            text=[f"Peak: {peak_val:,.0f} MW ({peak_ts:%H:%M})"],
            textposition="top center",
            textfont=dict(color=COLOR_PEAK, size=12),
            hovertemplate="<b>Expected Peak</b><br>%{x|%Y-%m-%d %H:%M}<br>%{y:,.2f} MW<extra></extra>",
        )
    )

    fig.update_layout(
        title=f"{mode_label} — Next 24 Hours from Origin {forecast_origin:%Y-%m-%d %H:%M}",
        xaxis_title="Target Timestamp",
        yaxis_title="Electricity Demand (MW)",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=40, r=20, t=75, b=40),
        height=460,
    )
    return fig


def build_historical_trend_chart(filtered_df: pd.DataFrame, granularity: str) -> go.Figure:
    """Plot hourly or daily historical Madhya Pradesh electricity demand."""
    fig = go.Figure()

    if granularity == "Hourly Demand":
        fig.add_trace(
            go.Scatter(
                x=filtered_df["timestamp"],
                y=filtered_df["demand_mw"],
                mode="lines",
                name="Hourly Demand (MW)",
                line=dict(color="#1f77b4", width=1.2),
                hovertemplate="<b>%{x|%Y-%m-%d %H:%M}</b><br>Demand: %{y:,.2f} MW<extra></extra>",
            )
        )
        title = "Historical Hourly Electricity Demand — Madhya Pradesh"
    else:
        daily = (
            filtered_df.assign(date=filtered_df["timestamp"].dt.floor("D"))
            .groupby("date", as_index=False)["demand_mw"]
            .agg(daily_mean="mean", daily_max="max", daily_min="min")
        )
        fig.add_trace(
            go.Scatter(
                x=daily["date"],
                y=daily["daily_max"],
                mode="lines",
                name="Daily Peak (MW)",
                line=dict(color=COLOR_PEAK, width=1.4, dash="dot"),
                hovertemplate="<b>%{x|%Y-%m-%d}</b><br>Daily Peak: %{y:,.2f} MW<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=daily["date"],
                y=daily["daily_mean"],
                mode="lines",
                name="Daily Mean (MW)",
                line=dict(color="#1f77b4", width=2.2),
                hovertemplate="<b>%{x|%Y-%m-%d}</b><br>Daily Mean: %{y:,.2f} MW<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=daily["date"],
                y=daily["daily_min"],
                mode="lines",
                name="Daily Minimum (MW)",
                line=dict(color="#2ca02c", width=1.4, dash="dash"),
                hovertemplate="<b>%{x|%Y-%m-%d}</b><br>Daily Min: %{y:,.2f} MW<extra></extra>",
            )
        )
        title = "Historical Daily Mean, Peak & Minimum Demand — Madhya Pradesh"

    fig.update_layout(
        title=title,
        xaxis_title="Timestamp / Date",
        yaxis_title="Electricity Demand (MW)",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=40, r=20, t=70, b=40),
        height=440,
    )
    return fig


def build_model_comparison_charts(comparison_df: pd.DataFrame) -> go.Figure:
    """Create side-by-side Plotly bar charts comparing MAE, RMSE, and MAPE across models."""
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("MAE and RMSE Comparison (MW)", "MAPE Comparison (%)"),
        horizontal_spacing=0.12,
    )

    colors = [COLOR_BASELINE, COLOR_ORIG_GBR, COLOR_GBR]

    fig.add_trace(
        go.Bar(
            x=comparison_df["model"],
            y=comparison_df["mae_mw"],
            name="MAE (MW)",
            marker_color=COLOR_BASELINE,
            text=comparison_df["mae_mw"].map(lambda v: f"{v:.1f}"),
            textposition="outside",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=comparison_df["model"],
            y=comparison_df["rmse_mw"],
            name="RMSE (MW)",
            marker_color=COLOR_ORIG_GBR,
            text=comparison_df["rmse_mw"].map(lambda v: f"{v:.1f}"),
            textposition="outside",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=comparison_df["model"],
            y=comparison_df["mape_pct"],
            name="MAPE (%)",
            marker_color=colors,
            text=comparison_df["mape_pct"].map(lambda v: f"{v:.2f}%"),
            textposition="outside",
            showlegend=False,
        ),
        row=1,
        col=2,
    )

    fig.update_yaxes(title_text="Error (MW)", row=1, col=1, rangemode="tozero")
    fig.update_yaxes(title_text="MAPE (%)", row=1, col=2, rangemode="tozero")
    fig.update_layout(
        barmode="group",
        height=430,
        margin=dict(l=40, r=20, t=70, b=60),
        legend=dict(orientation="h", yanchor="bottom", y=1.06, xanchor="left", x=0),
    )
    return fig


def build_horizon_error_chart(horizon_df: pd.DataFrame, metric_choice: str) -> go.Figure:
    """Plot horizon-by-horizon (1..24) comparison for the selected error metric."""
    metric_map = {
        "MAE (MW)": ("mae_mw", "Mean Absolute Error (MW)"),
        "RMSE (MW)": ("rmse_mw", "Root Mean Squared Error (MW)"),
        "MAPE (%)": ("mape_pct", "Mean Absolute Percentage Error (%)"),
    }
    suffix, y_label = metric_map[metric_choice]

    fig = go.Figure()
    series_specs = [
        (f"baseline_{suffix}", "Same-Hour-Previous-Day Baseline", COLOR_BASELINE, "dash"),
        (f"orig_gbr_{suffix}", "Original Gradient Boosting", COLOR_ORIG_GBR, "dot"),
        (f"imp_gbr_{suffix}", "Improved Gradient Boosting", COLOR_GBR, "solid"),
    ]
    for col, label, color, dash in series_specs:
        fig.add_trace(
            go.Scatter(
                x=horizon_df["horizon"],
                y=horizon_df[col],
                mode="lines+markers",
                name=label,
                line=dict(color=color, width=2.4, dash=dash),
                marker=dict(size=6),
            )
        )

    fig.update_layout(
        title=f"{metric_choice} Across Forecast Horizons (1–24 Hours Ahead)",
        xaxis_title="Forecast Horizon (Hours Ahead)",
        yaxis_title=y_label,
        xaxis=dict(dtick=2),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=40, r=20, t=70, b=40),
        height=430,
    )
    return fig

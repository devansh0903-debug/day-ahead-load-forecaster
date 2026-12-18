"""Interactive Plotly chart builders with clean spacing and dark-navy energy analytics styling."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Consistent color palette across every tab and chart.
COLOR_IMP_GBR = "#10b981"   # Emerald green (best model / positive outcome)
COLOR_BASELINE = "#06b6d4"  # Cyan (baseline reference)
COLOR_ORIG_GBR = "#f59e0b"  # Amber (original GBR)
COLOR_ELECTRIC = "#38bdf8"  # Electric blue (historical actuals / primary trend)
COLOR_TEAL = "#14b8a6"      # Teal accent
COLOR_PEAK = "#fb7185"      # Coral rose (peak demand highlight)
COLOR_GRID = "rgba(148, 163, 184, 0.14)"
COLOR_BG_PLOT = "rgba(10, 22, 45, 0.65)"
COLOR_TEXT = "#e2e8f0"
COLOR_MUTED = "#cbd5e1"


def _apply_energy_theme(
    fig: go.Figure,
    title: str,
    height: int = 470,
    top_margin: int = 76,
    bottom_margin: int = 105,
    legend_y: float = -0.22,
) -> go.Figure:
    """Apply consistent dark-navy styling with non-overlapping title and bottom legend."""
    fig.update_layout(
        template="plotly_dark",
        title=dict(
            text=title,
            font=dict(size=18, color="#f8fafc", family="Inter, Segoe UI, sans-serif"),
            x=0.01,
            y=0.96,
            xanchor="left",
            yanchor="top",
        ),
        paper_bgcolor="rgba(11, 23, 46, 0.72)",
        plot_bgcolor=COLOR_BG_PLOT,
        font=dict(family="Inter, Segoe UI, sans-serif", color=COLOR_TEXT, size=13.5),
        hoverlabel=dict(
            bgcolor="#0f172a",
            bordercolor="#38bdf8",
            font=dict(color="#f8fafc", size=13),
        ),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=legend_y,
            xanchor="left",
            x=0.0,
            bgcolor="rgba(0, 0, 0, 0)",
            font=dict(size=12.5, color=COLOR_TEXT),
            itemclick="toggleothers",
        ),
        margin=dict(l=64, r=28, t=top_margin, b=bottom_margin),
        height=height,
    )
    fig.update_xaxes(
        gridcolor=COLOR_GRID,
        zerolinecolor=COLOR_GRID,
        tickfont=dict(color=COLOR_MUTED, size=12.5),
        title_font=dict(color=COLOR_TEXT, size=14),
    )
    fig.update_yaxes(
        gridcolor=COLOR_GRID,
        zerolinecolor=COLOR_GRID,
        tickfont=dict(color=COLOR_MUTED, size=12.5),
        title_font=dict(color=COLOR_TEXT, size=14),
    )
    return fig


def build_overview_timeline_chart(demand_df: pd.DataFrame, test_start: pd.Timestamp) -> go.Figure:
    """Plot the full 2023–2025 daily mean coverage timeline with train/test boundary."""
    daily = (
        demand_df.assign(date=demand_df["timestamp"].dt.floor("D"))
        .groupby("date", as_index=False)["demand_mw"]
        .agg(daily_mean="mean", daily_max="max", daily_min="min")
    )
    latest_ts = demand_df["timestamp"].max()

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=daily["date"],
            y=daily["daily_max"],
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=daily["date"],
            y=daily["daily_min"],
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(56, 189, 248, 0.14)",
            name="Daily Min–Max Range (MW)",
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=daily["date"],
            y=daily["daily_mean"],
            mode="lines",
            name="Daily Mean Demand (MW)",
            line=dict(color=COLOR_ELECTRIC, width=2.2),
            hovertemplate="<b>%{x|%Y-%m-%d}</b><br>Daily Mean: %{y:,.1f} MW<extra></extra>",
        )
    )

    split_date = test_start.floor("D")
    fig.add_vline(
        x=split_date.timestamp() * 1000,
        line_width=1.8,
        line_dash="dash",
        line_color=COLOR_ORIG_GBR,
    )
    fig.add_annotation(
        x=split_date,
        y=0.96,
        yref="paper",
        text="Holdout Test Split (2025-05-27)",
        showarrow=False,
        xanchor="left",
        xshift=8,
        font=dict(color=COLOR_ORIG_GBR, size=12),
        bgcolor="rgba(10, 22, 45, 0.88)",
        bordercolor="rgba(245, 158, 11, 0.4)",
        borderpad=4,
    )

    fig.add_vline(
        x=latest_ts.floor("D").timestamp() * 1000,
        line_width=1.6,
        line_dash="dot",
        line_color=COLOR_PEAK,
    )
    fig.add_annotation(
        x=latest_ts.floor("D"),
        y=0.06,
        yref="paper",
        text="Latest Data: 2025-12-31",
        showarrow=False,
        xanchor="right",
        xshift=-8,
        font=dict(color=COLOR_PEAK, size=12),
        bgcolor="rgba(10, 22, 45, 0.88)",
        bordercolor="rgba(251, 113, 133, 0.4)",
        borderpad=4,
    )

    fig = _apply_energy_theme(
        fig,
        "Historical Data Coverage Timeline (2023–2025)",
        height=390,
        top_margin=72,
        bottom_margin=95,
        legend_y=-0.24,
    )
    fig.update_xaxes(title_text="Date")
    fig.update_yaxes(title_text="Electricity Demand (MW)")
    return fig


def build_24h_forecast_chart(
    forecast_df: pd.DataFrame,
    forecast_origin: pd.Timestamp,
    mode_label: str,
    pre_origin_actuals: pd.DataFrame | None = None,
) -> go.Figure:
    """Create interactive 24-hour forecast line/area chart with clean spacing and zero overlap."""
    fig = go.Figure()

    if pre_origin_actuals is not None and not pre_origin_actuals.empty:
        fig.add_trace(
            go.Scatter(
                x=pre_origin_actuals["timestamp"],
                y=pre_origin_actuals["demand_mw"],
                mode="lines",
                name="Observed Actuals (≤ Origin T)",
                line=dict(color=COLOR_ELECTRIC, width=2.5),
                hovertemplate="<b>Observed %{x|%Y-%m-%d %H:%M}</b><br>Actual: %{y:,.2f} MW<extra></extra>",
            )
        )

    fig.add_trace(
        go.Scatter(
            x=forecast_df["target_timestamp"],
            y=forecast_df["predicted_demand_mw"],
            mode="lines+markers",
            name="Improved GBR Forecast (MW)",
            line=dict(color=COLOR_IMP_GBR, width=3.2),
            marker=dict(size=7, color=COLOR_IMP_GBR, line=dict(color="#071124", width=1)),
            fill="tozeroy",
            fillcolor="rgba(16, 185, 129, 0.14)",
            hovertemplate="<b>Forecast %{x|%Y-%m-%d %H:%M}</b><br>Predicted: %{y:,.2f} MW<extra></extra>",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=forecast_df["target_timestamp"],
            y=forecast_df["baseline_same_hour_prev_day_mw"],
            mode="lines",
            name="Same-Hour Previous-Day Baseline (MW)",
            line=dict(color=COLOR_BASELINE, width=2.2, dash="dash"),
            hovertemplate="<b>%{x|%Y-%m-%d %H:%M}</b><br>Baseline (T-24h): %{y:,.2f} MW<extra></extra>",
        )
    )

    if forecast_df["actual_demand_mw"].notna().any():
        actual_sub = forecast_df.dropna(subset=["actual_demand_mw"])
        fig.add_trace(
            go.Scatter(
                x=actual_sub["target_timestamp"],
                y=actual_sub["actual_demand_mw"],
                mode="lines+markers",
                name="Post-Hoc Actuals (Backtest Reference)",
                line=dict(color="#f8fafc", width=2.1, dash="dot"),
                marker=dict(size=5, color="#f8fafc"),
                hovertemplate="<b>Backtest Actual %{x|%Y-%m-%d %H:%M}</b><br>Actual: %{y:,.2f} MW<extra></extra>",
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
            marker=dict(color=COLOR_PEAK, size=15, symbol="star", line=dict(color="#fff1f2", width=1)),
            text=[f"Peak: {peak_val:,.0f} MW ({peak_ts:%H:%M})"],
            textposition="top center",
            textfont=dict(color=COLOR_PEAK, size=12.5),
            hovertemplate="<b>Expected Peak Hour</b><br>%{x|%Y-%m-%d %H:%M}<br>%{y:,.2f} MW<extra></extra>",
        )
    )

    fig.add_vline(
        x=forecast_origin.timestamp() * 1000,
        line_width=2,
        line_dash="dash",
        line_color=COLOR_TEAL,
    )
    fig.add_annotation(
        x=forecast_origin,
        y=0.97,
        yref="paper",
        text=f"Forecast Origin T ({forecast_origin:%m-%d %H:%M})",
        showarrow=False,
        xanchor="left",
        xshift=8,
        font=dict(color=COLOR_TEAL, size=12),
        bgcolor="rgba(10, 22, 45, 0.88)",
        bordercolor="rgba(20, 184, 166, 0.45)",
        borderpad=4,
    )

    y_min = float(forecast_df["predicted_demand_mw"].min())
    if pre_origin_actuals is not None and not pre_origin_actuals.empty:
        y_min = min(y_min, float(pre_origin_actuals["demand_mw"].min()))
    y_max = max(
        float(forecast_df["predicted_demand_mw"].max()),
        float(forecast_df["baseline_same_hour_prev_day_mw"].max()),
    )
    if forecast_df["actual_demand_mw"].notna().any():
        y_max = max(y_max, float(forecast_df["actual_demand_mw"].max()))

    fig = _apply_energy_theme(
        fig,
        f"24-Hour Load Forecast Trajectory — Origin {forecast_origin:%Y-%m-%d %H:%M}",
        height=510,
        top_margin=76,
        bottom_margin=118,
        legend_y=-0.22,
    )
    fig.update_xaxes(title_text="Timestamp (Observed ≤ Origin T | Forecast T+1h to T+24h)")
    fig.update_yaxes(title_text="Electricity Demand (MW)", range=[max(0, y_min * 0.88), y_max * 1.15])
    fig.update_layout(hovermode="x unified")
    return fig


def build_24h_hourly_profile_chart(forecast_df: pd.DataFrame) -> go.Figure:
    """Create a color-coded hourly forecast bar chart highlighting peak and trough hours."""
    peak_idx = int(forecast_df["predicted_demand_mw"].idxmax())
    min_idx = int(forecast_df["predicted_demand_mw"].idxmin())

    bar_colors = []
    for idx in forecast_df.index:
        if idx == peak_idx:
            bar_colors.append(COLOR_PEAK)
        elif idx == min_idx:
            bar_colors.append(COLOR_ELECTRIC)
        else:
            bar_colors.append(COLOR_TEAL)

    labels = [f"+{int(h)}h ({ts:%H:%M})" for h, ts in zip(forecast_df["horizon"], forecast_df["target_timestamp"])]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=labels,
            y=forecast_df["predicted_demand_mw"],
            marker_color=bar_colors,
            name="Predicted Demand (MW)",
            hovertemplate="<b>%{x}</b><br>Predicted: %{y:,.2f} MW<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=labels,
            y=forecast_df["baseline_same_hour_prev_day_mw"],
            mode="markers",
            name="Previous-Day Same Hour (MW)",
            marker=dict(color=COLOR_ORIG_GBR, size=8, symbol="diamond"),
            hovertemplate="<b>%{x}</b><br>Baseline (T-24h): %{y:,.2f} MW<extra></extra>",
        )
    )

    fig = _apply_energy_theme(
        fig,
        "Hourly Forecast Profile (Coral = Peak Hour, Blue = Minimum Hour)",
        height=440,
        top_margin=72,
        bottom_margin=130,
        legend_y=-0.34,
    )
    fig.update_xaxes(title_text="Forecast Horizon (Target Hour)", tickangle=-35)
    fig.update_yaxes(title_text="Electricity Demand (MW)")
    fig.update_layout(hovermode="x unified")
    return fig


def build_historical_trend_chart(filtered_df: pd.DataFrame, granularity: str) -> go.Figure:
    """Plot hourly or daily historical demand with non-overlapping zoom controls and legend."""
    fig = go.Figure()

    if granularity == "Hourly Demand":
        fig.add_trace(
            go.Scatter(
                x=filtered_df["timestamp"],
                y=filtered_df["demand_mw"],
                mode="lines",
                name="Hourly Demand (MW)",
                line=dict(color=COLOR_ELECTRIC, width=1.4),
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
                line=dict(color=COLOR_PEAK, width=1.7, dash="dot"),
                hovertemplate="<b>%{x|%Y-%m-%d}</b><br>Daily Peak: %{y:,.2f} MW<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=daily["date"],
                y=daily["daily_mean"],
                mode="lines",
                name="Daily Mean (MW)",
                line=dict(color=COLOR_ELECTRIC, width=2.5),
                hovertemplate="<b>%{x|%Y-%m-%d}</b><br>Daily Mean: %{y:,.2f} MW<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=daily["date"],
                y=daily["daily_min"],
                mode="lines",
                name="Daily Minimum (MW)",
                line=dict(color=COLOR_IMP_GBR, width=1.7, dash="dash"),
                hovertemplate="<b>%{x|%Y-%m-%d}</b><br>Daily Min: %{y:,.2f} MW<extra></extra>",
            )
        )
        title = "Historical Daily Mean, Peak & Minimum Demand — Madhya Pradesh"

    fig = _apply_energy_theme(
        fig,
        title,
        height=530,
        top_margin=108,
        bottom_margin=120,
        legend_y=-0.34,
    )
    # Place range selector cleanly at top-left below the chart title; legend sits safely below the rangeslider.
    fig.update_xaxes(
        title_text="Timestamp / Date",
        rangeslider=dict(visible=True, bgcolor="rgba(15, 23, 42, 0.72)", thickness=0.07),
        rangeselector=dict(
            y=1.02,
            yanchor="bottom",
            x=0.0,
            xanchor="left",
            bgcolor="#13264a",
            activecolor="#0284c7",
            bordercolor="rgba(56, 189, 248, 0.25)",
            borderwidth=1,
            font=dict(color="#f8fafc", size=12),
            buttons=[
                dict(count=7, label="7D", step="day", stepmode="backward"),
                dict(count=1, label="1M", step="month", stepmode="backward"),
                dict(count=3, label="3M", step="month", stepmode="backward"),
                dict(count=6, label="6M", step="month", stepmode="backward"),
                dict(count=1, label="1Y", step="year", stepmode="backward"),
                dict(step="all", label="All"),
            ],
        ),
    )
    fig.update_yaxes(title_text="Electricity Demand (MW)")
    fig.update_layout(hovermode="x unified")
    return fig


def build_daily_profile_chart(filtered_df: pd.DataFrame) -> go.Figure:
    """Plot average and IQR (25th–75th percentile) demand by hour of day."""
    hourly = (
        filtered_df.assign(hour=filtered_df["timestamp"].dt.hour)
        .groupby("hour", as_index=False)["demand_mw"]
        .agg(
            mean_mw="mean",
            q25=lambda s: s.quantile(0.25),
            q75=lambda s: s.quantile(0.75),
        )
    )

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=hourly["hour"],
            y=hourly["q75"],
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=hourly["hour"],
            y=hourly["q25"],
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(6, 182, 212, 0.18)",
            name="25th–75th Percentile Band",
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=hourly["hour"],
            y=hourly["mean_mw"],
            mode="lines+markers",
            name="Mean Hourly Demand (MW)",
            line=dict(color=COLOR_BASELINE, width=2.8),
            marker=dict(size=7),
            hovertemplate="<b>Hour %{x:02d}:00</b><br>Mean: %{y:,.1f} MW<extra></extra>",
        )
    )

    fig = _apply_energy_theme(
        fig,
        "Average Diurnal Load Profile (Selected Range)",
        height=420,
        top_margin=72,
        bottom_margin=100,
        legend_y=-0.25,
    )
    fig.update_xaxes(title_text="Hour of Day (00:00–23:00)", dtick=2)
    fig.update_yaxes(title_text="Electricity Demand (MW)")
    fig.update_layout(hovermode="x unified")
    return fig


def build_monthly_yearly_comparison_chart(demand_df: pd.DataFrame) -> go.Figure:
    """Plot monthly average demand across 2023, 2024, and 2025 for seasonal comparison."""
    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    monthly = (
        demand_df.assign(
            year=demand_df["timestamp"].dt.year,
            month=demand_df["timestamp"].dt.month,
        )
        .groupby(["year", "month"], as_index=False)["demand_mw"]
        .mean()
    )

    year_colors = {2023: COLOR_BASELINE, 2024: COLOR_ORIG_GBR, 2025: COLOR_IMP_GBR}
    fig = go.Figure()
    for yr in sorted(monthly["year"].unique()):
        sub = monthly[monthly["year"] == yr].sort_values("month")
        fig.add_trace(
            go.Scatter(
                x=[month_names[m - 1] for m in sub["month"]],
                y=sub["demand_mw"],
                mode="lines+markers",
                name=f"{yr} Mean (MW)",
                line=dict(color=year_colors.get(int(yr), COLOR_ELECTRIC), width=2.6),
                marker=dict(size=7),
                hovertemplate=f"<b>%{{x}} {yr}</b><br>Mean Demand: %{{y:,.1f}} MW<extra></extra>",
            )
        )

    fig = _apply_energy_theme(
        fig,
        "Monthly Seasonal Comparison (2023–2025)",
        height=420,
        top_margin=72,
        bottom_margin=100,
        legend_y=-0.25,
    )
    fig.update_xaxes(title_text="Month")
    fig.update_yaxes(title_text="Average Demand (MW)")
    fig.update_layout(hovermode="x unified")
    return fig


def build_model_comparison_charts(comparison_df: pd.DataFrame) -> go.Figure:
    """Create side-by-side Plotly bar charts with consistent per-model colors."""
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("MAE and RMSE Comparison (MW)", "MAPE Comparison (%)"),
        horizontal_spacing=0.14,
    )

    model_colors = {
        "Same-Hour-Previous-Day Baseline": COLOR_BASELINE,
        "Original Gradient Boosting": COLOR_ORIG_GBR,
        "Improved Gradient Boosting": COLOR_IMP_GBR,
    }
    short_names = {
        "Same-Hour-Previous-Day Baseline": "Baseline (Prev Day)",
        "Original Gradient Boosting": "Original GBR",
        "Improved Gradient Boosting": "Improved GBR",
    }
    x_labels = [short_names.get(m, m) for m in comparison_df["model"]]
    colors = [model_colors.get(m, COLOR_ELECTRIC) for m in comparison_df["model"]]

    fig.add_trace(
        go.Bar(
            x=x_labels,
            y=comparison_df["mae_mw"],
            name="MAE (MW)",
            marker_color=colors,
            marker_line=dict(color="#0f172a", width=1),
            text=comparison_df["mae_mw"].map(lambda v: f"{v:.2f}"),
            textposition="outside",
            textfont=dict(size=12),
            hovertemplate="<b>%{x}</b><br>MAE: %{y:.2f} MW<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=x_labels,
            y=comparison_df["rmse_mw"],
            name="RMSE (MW)",
            marker_color=colors,
            marker_pattern_shape="/",
            opacity=0.82,
            text=comparison_df["rmse_mw"].map(lambda v: f"{v:.2f}"),
            textposition="outside",
            textfont=dict(size=12),
            hovertemplate="<b>%{x}</b><br>RMSE: %{y:.2f} MW<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=x_labels,
            y=comparison_df["mape_pct"],
            name="MAPE (%)",
            marker_color=colors,
            text=comparison_df["mape_pct"].map(lambda v: f"{v:.2f}%"),
            textposition="outside",
            textfont=dict(size=12),
            showlegend=False,
            hovertemplate="<b>%{x}</b><br>MAPE: %{y:.2f}%<extra></extra>",
        ),
        row=1,
        col=2,
    )

    fig = _apply_energy_theme(
        fig,
        "Three-Model Error Comparison (125,352 Holdout Test Rows)",
        height=470,
        top_margin=92,
        bottom_margin=95,
        legend_y=-0.20,
    )
    fig.update_yaxes(title_text="Error (MW)", row=1, col=1, rangemode="tozero", range=[0, comparison_df["rmse_mw"].max() * 1.22])
    fig.update_yaxes(title_text="MAPE (%)", row=1, col=2, rangemode="tozero", range=[0, comparison_df["mape_pct"].max() * 1.24])
    fig.update_layout(barmode="group")
    return fig


def build_horizon_error_chart(horizon_df: pd.DataFrame, metric_choice: str) -> go.Figure:
    """Plot horizon-by-horizon (1..24) comparison with consistent model colors."""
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
        (f"imp_gbr_{suffix}", "Improved Gradient Boosting", COLOR_IMP_GBR, "solid"),
    ]
    for col, label, color, dash in series_specs:
        fig.add_trace(
            go.Scatter(
                x=horizon_df["horizon"],
                y=horizon_df[col],
                mode="lines+markers",
                name=label,
                line=dict(color=color, width=2.8, dash=dash),
                marker=dict(size=6),
                hovertemplate=f"<b>{label}</b><br>Horizon +%{{x}}h: %{{y:.2f}}<extra></extra>",
            )
        )

    fig = _apply_energy_theme(
        fig,
        f"{metric_choice} Across Forecast Horizons (1 to 24 Hours Ahead)",
        height=460,
        top_margin=74,
        bottom_margin=100,
        legend_y=-0.22,
    )
    fig.update_xaxes(title_text="Forecast Horizon (Hours Ahead)", dtick=2)
    fig.update_yaxes(title_text=y_label)
    fig.update_layout(hovermode="x unified")
    return fig

"""Streamlit energy analytics dashboard for Madhya Pradesh Day-Ahead Load Forecasting."""

from __future__ import annotations

import html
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
    build_24h_hourly_profile_chart,
    build_daily_profile_chart,
    build_historical_trend_chart,
    build_horizon_error_chart,
    build_model_comparison_charts,
    build_monthly_yearly_comparison_chart,
    build_overview_timeline_chart,
)
from forecasting import (  # noqa: E402
    MODEL_FEATURES,
    TEST_START_ORIGIN,
    classify_origin_mode,
    compute_forecast_insights,
    generate_24h_forecast,
    get_valid_origin_bounds,
    load_demand_data,
    load_evaluation_reports,
    load_model,
)

st.set_page_config(
    page_title="MP Grid Analytics | Day-Ahead Load Forecaster",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_custom_css() -> None:
    """Inject systematic dark-navy energy analytics styling with generous spacing and larger typography."""
    st.markdown(
        """
        <style>
        *, *::before, *::after {
            box-sizing: border-box;
        }

        /* Core dark navy canvas & increased base typography */
        html, body, .stApp {
            background: radial-gradient(circle at top right, #0f254d 0%, #071124 48%, #050c1a 100%);
            color: #e2e8f0;
            font-family: "Inter", "Segoe UI", system-ui, -apple-system, sans-serif;
            font-size: 16px;
        }
        .block-container {
            max-width: 1380px;
            padding: 1.6rem 2.2rem 3rem 2.2rem;
        }
        [data-testid="stHeader"] {
            background: rgba(7, 17, 36, 0.82);
            backdrop-filter: blur(8px);
        }

        /* Sidebar */
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0a1730 0%, #061022 100%);
            border-right: 1px solid rgba(56, 189, 248, 0.20);
        }
        [data-testid="stSidebar"] * {
            color: #e2e8f0;
        }
        [data-testid="stSidebar"] .stMarkdown p,
        [data-testid="stSidebar"] label {
            font-size: 0.96rem !important;
            line-height: 1.5;
        }

        /* Hero Header */
        .hero-banner {
            background: linear-gradient(135deg, rgba(14, 42, 84, 0.94) 0%, rgba(11, 29, 61, 0.95) 55%, rgba(13, 59, 76, 0.90) 100%);
            border: 1px solid rgba(56, 189, 248, 0.30);
            border-radius: 16px;
            padding: 1.5rem 1.85rem;
            margin-bottom: 1.15rem;
            box-shadow: 0 12px 32px rgba(0, 0, 0, 0.40);
        }
        .hero-badge {
            display: inline-block;
            background: rgba(6, 182, 212, 0.18);
            border: 1px solid rgba(34, 211, 238, 0.45);
            color: #67e8f9;
            font-size: 0.82rem;
            font-weight: 600;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            padding: 0.26rem 0.75rem;
            border-radius: 999px;
            margin-bottom: 0.65rem;
        }
        .hero-title {
            font-size: 2.15rem;
            font-weight: 750;
            color: #f8fafc;
            margin: 0 0 0.45rem 0;
            line-height: 1.2;
        }
        .hero-subtitle {
            color: #cbd5e1;
            font-size: 1.04rem;
            margin: 0;
            line-height: 1.5;
        }

        /* Notice & Highlight Banners */
        .notice-banner {
            background: linear-gradient(90deg, rgba(245, 158, 11, 0.16) 0%, rgba(15, 31, 61, 0.88) 100%);
            border: 1px solid rgba(245, 158, 11, 0.45);
            border-left: 4px solid #f59e0b;
            border-radius: 12px;
            padding: 1rem 1.25rem;
            margin-bottom: 1.35rem;
            color: #fef3c7;
            font-size: 0.98rem;
            line-height: 1.55;
        }
        .winner-banner {
            background: linear-gradient(90deg, rgba(16, 185, 129, 0.18) 0%, rgba(11, 31, 56, 0.92) 100%);
            border: 1px solid rgba(16, 185, 129, 0.48);
            border-left: 4px solid #10b981;
            border-radius: 12px;
            padding: 1.05rem 1.25rem;
            margin-bottom: 1.35rem;
            color: #d1fae5;
            font-size: 1.0rem;
            line-height: 1.55;
        }

        /* Responsive KPI Grid — prevents horizontal clipping at any viewport width */
        .kpi-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(215px, 1fr));
            gap: 1.05rem;
            width: 100%;
            margin: 0.4rem 0 1.4rem 0;
        }
        .kpi-card {
            background: linear-gradient(145deg, rgba(18, 38, 74, 0.92), rgba(10, 22, 46, 0.96));
            border: 1px solid rgba(56, 189, 248, 0.24);
            border-radius: 14px;
            padding: 1.15rem 1.25rem;
            box-shadow: 0 8px 22px rgba(0, 0, 0, 0.30);
            min-width: 0;
            overflow-wrap: break-word;
        }
        .kpi-card.accent-emerald {
            border-color: rgba(16, 185, 129, 0.45);
            background: linear-gradient(145deg, rgba(13, 52, 56, 0.92), rgba(9, 24, 46, 0.96));
        }
        .kpi-card.accent-coral {
            border-color: rgba(251, 113, 133, 0.45);
            background: linear-gradient(145deg, rgba(58, 22, 48, 0.90), rgba(12, 22, 46, 0.96));
        }
        .kpi-card.accent-cyan {
            border-color: rgba(6, 182, 212, 0.45);
            background: linear-gradient(145deg, rgba(12, 46, 68, 0.92), rgba(9, 22, 45, 0.96));
        }
        .kpi-label {
            font-size: 0.86rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #94a3b8;
            margin-bottom: 0.42rem;
        }
        .kpi-value {
            font-size: 1.72rem;
            font-weight: 750;
            color: #f8fafc;
            line-height: 1.18;
            margin-bottom: 0.32rem;
        }
        .kpi-sub {
            font-size: 0.90rem;
            color: #7dd3fc;
            line-height: 1.35;
        }
        .kpi-sub.emerald {
            color: #6ee7b7;
        }
        .kpi-sub.coral {
            color: #fda4af;
        }

        /* Section headers & structured info panels */
        .section-heading {
            font-size: 1.28rem;
            font-weight: 700;
            color: #f8fafc;
            margin: 1.45rem 0 0.25rem 0;
            padding-bottom: 0.35rem;
            border-bottom: 1px solid rgba(56, 189, 248, 0.18);
        }
        .section-caption {
            font-size: 0.95rem;
            color: #94a3b8;
            margin: 0 0 0.9rem 0;
        }
        .info-panel {
            background: linear-gradient(155deg, rgba(15, 31, 61, 0.90), rgba(10, 21, 42, 0.96));
            border: 1px solid rgba(56, 189, 248, 0.20);
            border-radius: 14px;
            padding: 1.25rem 1.45rem;
            box-shadow: 0 6px 18px rgba(0, 0, 0, 0.28);
            margin-bottom: 1rem;
        }
        .info-panel h4 {
            color: #38bdf8;
            margin-top: 0;
            margin-bottom: 0.65rem;
            font-size: 1.12rem;
        }
        .info-panel p, .info-panel li {
            color: #cbd5e1;
            font-size: 0.98rem;
            line-height: 1.62;
        }

        /* Tabs */
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.6rem;
            background: rgba(12, 26, 54, 0.78);
            padding: 0.45rem;
            border-radius: 12px;
            border: 1px solid rgba(56, 189, 248, 0.22);
            margin-bottom: 1.1rem;
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 8px;
            padding: 0.65rem 1.25rem;
            color: #94a3b8;
            font-weight: 600;
            font-size: 0.98rem;
        }
        .stTabs [aria-selected="true"] {
            background: linear-gradient(135deg, #0284c7, #0d9488) !important;
            color: #ffffff !important;
        }

        /* Expanders, buttons & readable markdown */
        .stMarkdown p, .stMarkdown li {
            font-size: 1rem;
            line-height: 1.6;
        }
        [data-testid="stExpander"] {
            background: rgba(12, 25, 50, 0.76);
            border: 1px solid rgba(56, 189, 248, 0.20);
            border-radius: 12px;
            margin-top: 0.85rem;
        }
        .stDownloadButton button {
            background: linear-gradient(135deg, #0284c7, #0d9488);
            color: #ffffff;
            border: none;
            border-radius: 10px;
            font-weight: 600;
            font-size: 0.96rem;
            padding: 0.55rem 1.15rem;
        }
        .stDownloadButton button:hover {
            background: linear-gradient(135deg, #0ea5e9, #14b8a6);
            color: #ffffff;
        }
        h1, h2, h3, h4 {
            color: #f1f5f9;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_grid(cards: list[dict[str, str]]) -> None:
    """Render a responsive CSS-grid row of gradient KPI cards without overflow clipping."""
    card_html_parts = []
    for card in cards:
        accent = card.get("accent", "")
        sub_tone = card.get("sub_tone", "")
        card_cls = f"kpi-card {accent}".strip()
        sub_cls = f"kpi-sub {sub_tone}".strip()
        card_html_parts.append(
            f'<div class="{card_cls}">'
            f'<div class="kpi-label">{html.escape(card["label"])}</div>'
            f'<div class="kpi-value">{html.escape(card["value"])}</div>'
            f'<div class="{sub_cls}">{html.escape(card["subtitle"])}</div>'
            f"</div>"
        )
    st.markdown(f'<div class="kpi-grid">{"".join(card_html_parts)}</div>', unsafe_allow_html=True)


def render_section_header(title: str, caption: str) -> None:
    """Render a clean, consistent section heading with a descriptive caption."""
    st.markdown(
        f'<div class="section-heading">{html.escape(title)}</div>'
        f'<p class="section-caption">{html.escape(caption)}</p>',
        unsafe_allow_html=True,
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
    """Render the Overview tab with responsive KPI cards, timeline, and model architecture."""
    imp_row = comparison_df.loc[comparison_df["model"] == "Improved Gradient Boosting"].iloc[0]
    base_row = comparison_df.loc[comparison_df["model"] == "Same-Hour-Previous-Day Baseline"].iloc[0]

    render_kpi_grid(
        [
            {
                "label": "Data Coverage",
                "value": "2023 – 2025",
                "subtitle": f"{demand_df['timestamp'].min():%Y-%m-%d} to {latest_ts:%Y-%m-%d}",
                "accent": "accent-cyan",
            },
            {
                "label": "Historical Observations",
                "value": f"{len(demand_df):,} hrs",
                "subtitle": "Continuous MP hourly load (0 gaps)",
            },
            {
                "label": "Selected Model",
                "value": "Improved GBR",
                "subtitle": f"{imp_row['mae_mw']:.2f} MW MAE · {imp_row['mape_pct']:.2f}% MAPE",
                "accent": "accent-emerald",
                "sub_tone": "emerald",
            },
            {
                "label": "Forecast Horizon",
                "value": "24 Hours",
                "subtitle": "Single-origin T+1h through T+24h",
            },
        ]
    )

    render_section_header(
        "Historical Data Coverage Timeline",
        "Daily average electricity demand and min–max range across Madhya Pradesh (2023–2025), marking the purged holdout test split.",
    )
    timeline_fig = build_overview_timeline_chart(demand_df, TEST_START_ORIGIN)
    st.plotly_chart(timeline_fig, width="stretch")

    render_section_header(
        "Model Architecture & Feature Specification",
        "Overview of the ICED NITI Aayog dataset, purged chronological split, and exact 11 model input features.",
    )
    left, right = st.columns([1.1, 1], gap="large")
    with left:
        st.markdown(
            f"""
            <div class="info-panel">
                <h4>⚡ Madhya Pradesh Load Forecasting Architecture</h4>
                <ul>
                    <li><strong>Data Source:</strong> India Climate and Energy Dashboard (<strong>ICED</strong>), <strong>NITI Aayog</strong> (Madhya Pradesh hourly demand met in MW; Maharashtra and footer rows excluded).</li>
                    <li><strong>Model:</strong> <code>sklearn.ensemble.GradientBoostingRegressor</code> (150 trees, depth 5, learning rate 0.08, subsample 0.8) loaded from <code>models/improved_gradient_boosting_model.pkl</code>.</li>
                    <li><strong>Purged Chronological Split:</strong> <code>20,866</code> training origins (<code>500,784</code> rows, <code>2023-01-08</code>–<code>2025-05-26 09:00</code>) and <code>5,223</code> unseen test origins (<code>125,352</code> rows, <code>2025-05-27 09:00</code>–<code>2025-12-30 23:00</code>).</li>
                    <li><strong>Accuracy Gain:</strong> Reduces test MAE from <strong>{base_row['mae_mw']:.2f} MW</strong> (Baseline) to <strong>{imp_row['mae_mw']:.2f} MW</strong> (<strong>-11.1%</strong>).</li>
                </ul>
            </div>
            <div class="info-panel">
                <h4>📌 Historical-Data Limitation Notice</h4>
                <p>
                    The latest verified actual observation in <code>mp_hourly_demand.csv</code> is
                    <strong>{latest_ts:%Y-%m-%d %H:%M:%S}</strong> (31 December 2025). Any default forecast generated from
                    <code>2025-12-31 23:00:00</code> produces predictions for <code>2026-01-01</code> as a
                    <strong>historical-origin forecast</strong>; updated official MP demand records are required for live forecasting.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with right:
        st.markdown("#### Exact 11 Model Input Features (Training Order)")
        st.caption(
            f"Valid forecast origins span `{earliest_origin:%Y-%m-%d %H:%M}` to `{latest_ts:%Y-%m-%d %H:%M}`. "
            "All inputs are computed strictly at or before origin T."
        )
        feature_table = pd.DataFrame(
            {
                "#": range(1, len(MODEL_FEATURES) + 1),
                "Feature Name": MODEL_FEATURES,
                "Information Window": [
                    "Demand at Origin T",
                    "Demand at T - 24h",
                    "Demand at T - 48h",
                    "Demand at T - 168h",
                    "Mean [T - 23h .. T]",
                    "Target Hour (0–23)",
                    "Target Day of Week (0–6)",
                    "Target Month (1–12)",
                    "Target Weekend (0/1)",
                    "Forecast Horizon (1–24)",
                    "Demand at (T + h - 24h) ≤ T",
                ],
            }
        )
        st.dataframe(feature_table, width="stretch", hide_index=True, height=440)


def render_forecast_tab(
    demand_df: pd.DataFrame,
    model,
    forecast_origin: pd.Timestamp,
    latest_ts: pd.Timestamp,
) -> None:
    """Render the flagship Next 24-Hour Forecast and Forecast Insights tab."""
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

    fifth_card = (
        {
            "label": "Future Actuals",
            "value": "Unavailable",
            "subtitle": f"Target > {latest_ts:%Y-%m-%d %H:%M}",
        }
        if insights["available_actual_hours"] == 0
        else {
            "label": "Backtest MAE",
            "value": f"{insights['backtest_mae_mw']:,.1f} MW" if insights["backtest_mae_mw"] is not None else "N/A",
            "subtitle": f"{insights['available_actual_hours']}/24 actual hours matched",
            "accent": "accent-emerald",
            "sub_tone": "emerald",
        }
    )

    render_kpi_grid(
        [
            {
                "label": "Forecast Origin (T)",
                "value": f"{forecast_origin:%Y-%m-%d}",
                "subtitle": f"Issued at {forecast_origin:%H:%M} hrs",
                "accent": "accent-cyan",
            },
            {
                "label": "Predicted Peak Demand",
                "value": f"{insights['max_mw']:,.1f} MW",
                "subtitle": f"Peak at {insights['peak_timestamp']:%H:%M} (+{insights['peak_horizon']}h)",
                "accent": "accent-coral",
                "sub_tone": "coral",
            },
            {
                "label": "Predicted Minimum",
                "value": f"{insights['min_mw']:,.1f} MW",
                "subtitle": f"Low at {insights['min_timestamp']:%H:%M} (+{insights['min_horizon']}h)",
            },
            {
                "label": "Average Predicted",
                "value": f"{insights['avg_mw']:,.1f} MW",
                "subtitle": f"Daily spread: {insights['max_mw'] - insights['min_mw']:,.1f} MW",
                "accent": "accent-emerald",
                "sub_tone": "emerald",
            },
            fifth_card,
        ]
    )

    render_section_header(
        "Next 24-Hour Load Trajectory",
        "Observed actuals up to origin T (left of dashed divider) compared against 24-hour predictions and previous-day baseline (right).",
    )

    pre_origin_start = forecast_origin - pd.Timedelta(hours=23)
    pre_origin_actuals = demand_df[
        (demand_df["timestamp"] >= pre_origin_start) & (demand_df["timestamp"] <= forecast_origin)
    ][["timestamp", "demand_mw"]]

    forecast_fig = build_24h_forecast_chart(
        forecast_df=forecast_df,
        forecast_origin=forecast_origin,
        mode_label=mode_label,
        pre_origin_actuals=pre_origin_actuals,
    )
    st.plotly_chart(forecast_fig, width="stretch")

    render_section_header(
        "Hourly Forecast Profile",
        "Horizon-by-horizon demand distribution highlighting the expected peak hour (coral) and minimum demand hour (blue).",
    )
    profile_fig = build_24h_hourly_profile_chart(forecast_df)
    st.plotly_chart(profile_fig, width="stretch")

    peak_h = insights["peak_horizon"]
    min_h = insights["min_horizon"]

    export_df = forecast_df.copy()
    export_df["forecast_origin"] = export_df["forecast_origin"].dt.strftime("%Y-%m-%d %H:%M")
    export_df["target_timestamp"] = export_df["target_timestamp"].dt.strftime("%Y-%m-%d %H:%M")
    export_df["demand_status"] = export_df["horizon"].map(
        lambda h: "Peak Hour" if h == peak_h else ("Low Hour" if h == min_h else "Normal")
    )

    render_section_header(
        "Hourly Forecast Schedule & Export",
        "Inspect all 24 predicted hourly values in MW or download the forecast table as CSV.",
    )
    dl_col, info_col = st.columns([1.1, 2.4], gap="medium")
    with dl_col:
        st.download_button(
            label="⬇ Download 24-Hour Forecast (CSV)",
            data=export_df.to_csv(index=False).encode("utf-8"),
            file_name=f"mp_24h_forecast_{forecast_origin:%Y%m%d_%H%M}.csv",
            mime="text/csv",
        )
    with info_col:
        if insights["available_actual_hours"] == 0:
            st.caption(
                f"Historical-origin forecast targets (`{forecast_df['target_timestamp'].min():%Y-%m-%d %H:%M}` to "
                f"`{forecast_df['target_timestamp'].max():%Y-%m-%d %H:%M}`) lie after `{latest_ts:%Y-%m-%d %H:%M}`; "
                "actual demand is unavailable and never fabricated."
            )

    with st.expander("📋 Hourly Forecast Table (Peak & Low Demand Indicators)", expanded=True):
        display_df = export_df.rename(
            columns={
                "forecast_origin": "Forecast Origin",
                "target_timestamp": "Target Timestamp",
                "horizon": "Horizon (h)",
                "predicted_demand_mw": "Predicted Demand (MW)",
                "baseline_same_hour_prev_day_mw": "Previous-Day Baseline (MW)",
                "actual_demand_mw": "Actual Demand (MW)",
                "demand_status": "Load Indicator",
            }
        )
        display_df["Load Indicator"] = display_df["Load Indicator"].replace(
            {"Peak Hour": "🔴 Peak Hour", "Low Hour": "🔵 Low Hour", "Normal": "🟢 Normal"}
        )

        def _highlight_row(row: pd.Series) -> list[str]:
            indicator = str(row["Load Indicator"])
            if "Peak" in indicator:
                return ["background-color: rgba(251, 113, 133, 0.22); color: #fff1f2; font-weight: 600;"] * len(row)
            if "Low" in indicator:
                return ["background-color: rgba(56, 189, 248, 0.20); color: #e0f2fe; font-weight: 600;"] * len(row)
            return [""] * len(row)

        styled = (
            display_df.style.apply(_highlight_row, axis=1)
            .format(
                {
                    "Predicted Demand (MW)": "{:,.2f}",
                    "Previous-Day Baseline (MW)": "{:,.2f}",
                    "Actual Demand (MW)": lambda x: "Unavailable" if pd.isna(x) else f"{x:,.2f}",
                }
            )
        )
        st.dataframe(styled, width="stretch", hide_index=True)

    with st.expander("🔍 Inspect Exact 11 Model Input Features (Leak-Free Verification)"):
        st.caption(
            f"All 11 inputs passed to `improved_gradient_boosting_model.pkl` in exact order for origin `{forecast_origin:%Y-%m-%d %H:%M}`:"
        )
        st.dataframe(features_df[MODEL_FEATURES].round(2), width="stretch", hide_index=True)


def render_historical_tab(demand_df: pd.DataFrame) -> None:
    """Render the Historical Demand exploration tab with clean spacing and responsive cards."""
    min_date = demand_df["timestamp"].min().date()
    max_date = demand_df["timestamp"].max().date()

    render_section_header(
        "Filter Historical Observations",
        "Select a date window between 2023-01-01 and 2025-12-31, choose granularity, or export the filtered series.",
    )
    ctrl1, ctrl2, ctrl3 = st.columns([1.8, 1.5, 1.1], gap="medium")
    with ctrl1:
        selected_dates = st.date_input(
            "Date Range",
            value=(pd.Timestamp("2025-01-01").date(), max_date),
            min_value=min_date,
            max_value=max_date,
            help="Filter historical Madhya Pradesh hourly demand between 2023-01-01 and 2025-12-31.",
        )
    with ctrl2:
        granularity = st.radio(
            "Time-Series Granularity",
            options=["Daily Summary (Mean / Peak / Min)", "Hourly Demand"],
            horizontal=True,
        )

    if not isinstance(selected_dates, tuple) or len(selected_dates) != 2:
        st.warning("Please select both a start date and an end date to display historical demand.")
        return

    start_date, end_date = selected_dates
    if start_date > end_date:
        st.error("Start date must be on or before end date.")
        return

    mask = (demand_df["timestamp"].dt.date >= start_date) & (demand_df["timestamp"].dt.date <= end_date)
    filtered_df = demand_df.loc[mask].copy()
    if filtered_df.empty:
        st.warning("No historical records found in the selected date range.")
        return

    with ctrl3:
        st.markdown("<div style='height:1.65rem'></div>", unsafe_allow_html=True)
        export_hist = filtered_df.copy()
        export_hist["timestamp"] = export_hist["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")
        st.download_button(
            label="⬇ Download Filtered CSV",
            data=export_hist.to_csv(index=False).encode("utf-8"),
            file_name=f"mp_historical_demand_{start_date:%Y%m%d}_{end_date:%Y%m%d}.csv",
            mime="text/csv",
        )

    render_kpi_grid(
        [
            {
                "label": "Hours in Range",
                "value": f"{len(filtered_df):,}",
                "subtitle": f"{start_date} to {end_date}",
                "accent": "accent-cyan",
            },
            {
                "label": "Average Demand",
                "value": f"{filtered_df['demand_mw'].mean():,.1f} MW",
                "subtitle": "Mean hourly load",
            },
            {
                "label": "Maximum Demand",
                "value": f"{filtered_df['demand_mw'].max():,.1f} MW",
                "subtitle": "Peak observed in range",
                "accent": "accent-coral",
                "sub_tone": "coral",
            },
            {
                "label": "Minimum Demand",
                "value": f"{filtered_df['demand_mw'].min():,.1f} MW",
                "subtitle": "Lowest observed in range",
                "accent": "accent-emerald",
                "sub_tone": "emerald",
            },
        ]
    )

    render_section_header(
        "Historical Load Trend",
        "Use the timeframe buttons (7D–1Y, All) or bottom range slider to zoom into specific weeks or seasons.",
    )
    trend_fig = build_historical_trend_chart(filtered_df, granularity)
    st.plotly_chart(trend_fig, width="stretch")

    render_section_header(
        "Intraday & Seasonal Demand Patterns",
        "Compare the typical 24-hour diurnal load shape in the selected range against 2023–2025 monthly seasonality.",
    )
    col_left, col_right = st.columns(2, gap="large")
    with col_left:
        daily_profile_fig = build_daily_profile_chart(filtered_df)
        st.plotly_chart(daily_profile_fig, width="stretch")
    with col_right:
        monthly_fig = build_monthly_yearly_comparison_chart(demand_df)
        st.plotly_chart(monthly_fig, width="stretch")


def render_performance_tab(comparison_df: pd.DataFrame, horizon_df: pd.DataFrame) -> None:
    """Render the Model Performance comparison, KPI cards, and horizon-wise charts tab."""
    imp = comparison_df.loc[comparison_df["model"] == "Improved Gradient Boosting"].iloc[0]
    base = comparison_df.loc[comparison_df["model"] == "Same-Hour-Previous-Day Baseline"].iloc[0]
    orig = comparison_df.loc[comparison_df["model"] == "Original Gradient Boosting"].iloc[0]

    st.markdown(
        f"""
        <div class="winner-banner">
            🏆 <strong>Best Overall Model: Improved Gradient Boosting Regressor</strong> —
            Achieves <strong>{imp['mae_mw']:.2f} MW MAE</strong>, <strong>{imp['rmse_mw']:.2f} MW RMSE</strong>,
            and <strong>{imp['mape_pct']:.2f}% MAPE</strong> across <strong>125,352 holdout test rows</strong>
            (<code>5,223</code> unseen origins), beating the Baseline by <strong>{base['mae_mw'] - imp['mae_mw']:.2f} MW MAE (-11.1%)</strong>
            and Original GBR by <strong>{orig['mae_mw'] - imp['mae_mw']:.2f} MW MAE (-36.8%)</strong>.
        </div>
        """,
        unsafe_allow_html=True,
    )

    render_kpi_grid(
        [
            {
                "label": "Improved GBR MAE",
                "value": f"{imp['mae_mw']:.2f} MW",
                "subtitle": f"Baseline: {base['mae_mw']:.2f} | Orig: {orig['mae_mw']:.2f}",
                "accent": "accent-emerald",
                "sub_tone": "emerald",
            },
            {
                "label": "Improved GBR RMSE",
                "value": f"{imp['rmse_mw']:.2f} MW",
                "subtitle": f"Baseline: {base['rmse_mw']:.2f} | Orig: {orig['rmse_mw']:.2f}",
                "accent": "accent-emerald",
                "sub_tone": "emerald",
            },
            {
                "label": "Improved GBR MAPE",
                "value": f"{imp['mape_pct']:.2f}%",
                "subtitle": f"Baseline: {base['mape_pct']:.2f}% | Orig: {orig['mape_pct']:.2f}%",
                "accent": "accent-emerald",
                "sub_tone": "emerald",
            },
            {
                "label": "Holdout Test Set",
                "value": f"{int(imp['test_rows']):,}",
                "subtitle": "5,223 origins × 24 horizons",
                "accent": "accent-cyan",
            },
        ]
    )

    render_section_header(
        "Overall Three-Model Benchmark",
        "Consistent color coding across all plots: Cyan = Baseline, Amber = Original GBR, Emerald = Improved GBR.",
    )
    comp_fig = build_model_comparison_charts(comparison_df)
    st.plotly_chart(comp_fig, width="stretch")

    render_section_header(
        "Horizon-Wise Accuracy (+1h to +24h)",
        "Inspect how forecast error evolves as predictions extend further from forecast origin T.",
    )
    metric_choice = st.selectbox(
        "Select Horizon Evaluation Metric",
        options=["MAE (MW)", "RMSE (MW)", "MAPE (%)"],
        index=0,
        help="Compare all three models separately at each forecast horizon from +1h to +24h.",
    )
    horizon_fig = build_horizon_error_chart(horizon_df, metric_choice)
    st.plotly_chart(horizon_fig, width="stretch")

    with st.expander("📊 Full Three-Model Evaluation Table", expanded=False):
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

    render_section_header(
        "Evaluation Metric Guide",
        "How each metric measures forecasting error on Madhya Pradesh electricity demand.",
    )
    m1, m2, m3 = st.columns(3, gap="medium")
    with m1:
        st.markdown(
            """
            <div class="info-panel">
                <h4>MAE (Mean Absolute Error)</h4>
                <p>Average absolute gap between predicted and actual demand in <strong>MW</strong>. Directly reflects typical hourly error size.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with m2:
        st.markdown(
            """
            <div class="info-panel">
                <h4>RMSE (Root Mean Squared Error)</h4>
                <p>Square root of average squared errors in <strong>MW</strong>. Penalizes large spikes heavily, highlighting peak-hour misses.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with m3:
        st.markdown(
            """
            <div class="info-panel">
                <h4>MAPE (Mean Absolute Percentage Error)</h4>
                <p>Average absolute error as a <strong>percentage</strong> of actual load, showing relative accuracy across winter peaks and monsoon lows.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )


def main() -> None:
    inject_custom_css()

    try:
        demand_df = cached_demand_data()
        model = cached_model()
        comparison_df, horizon_df = cached_reports()
        earliest_origin, latest_ts = get_valid_origin_bounds(demand_df)
    except Exception as exc:
        st.error(f"Dashboard initialization failed: {exc}")
        st.stop()

    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-badge">⚡ Madhya Pradesh Grid Analytics · ICED NITI Aayog</div>
            <h1 class="hero-title">Day-Ahead Electricity Load Forecasting Dashboard</h1>
            <p class="hero-subtitle">
                Single-origin 24-hour electricity demand forecasting (MW) powered by an Improved Gradient Boosting Regressor (11 leak-free features).
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div class="notice-banner">
            ⚠️ <strong>Historical Dataset Notice:</strong> Official ICED hourly demand observations span
            <code>{demand_df['timestamp'].min():%Y-%m-%d %H:%M}</code> through
            <strong><code>{latest_ts:%Y-%m-%d %H:%M:%S}</code></strong> (31 December 2025).
            The default forecast from <code>2025-12-31 23:00:00</code> is a <strong>historical-origin forecast</strong> for
            <code>2026-01-01</code>, not a live or current real-time forecast.
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.markdown("## ⚡ MP Grid Controls")
        st.caption("Configure the single forecast origin T for T+1h through T+24h predictions.")

        forecast_mode = st.radio(
            "Forecast Mode",
            options=[
                "Latest Historical-Origin Forecast (2025-12-31 23:00)",
                "Historical Backtest (Custom Origin)",
            ],
            index=0,
            help="Choose the final dataset timestamp for out-of-sample forecasting or pick any past origin for backtesting.",
        )

        if forecast_mode.startswith("Latest"):
            forecast_origin = latest_ts
            st.success(f"Origin T locked to `{forecast_origin:%Y-%m-%d %H:%M}`")
        else:
            default_backtest = pd.Timestamp("2025-10-15 23:00:00")
            selected_date = st.date_input(
                "Forecast Origin Date",
                value=default_backtest.date(),
                min_value=earliest_origin.date(),
                max_value=latest_ts.date(),
                help="Requires at least 168 prior hours (earliest valid date: 2023-01-08).",
            )
            selected_hour = st.slider(
                "Forecast Origin Hour (0–23)",
                min_value=0,
                max_value=23,
                value=23,
                help="Hour of day at which the 24-hour forecast is issued.",
            )
            forecast_origin = pd.Timestamp(selected_date) + pd.Timedelta(hours=int(selected_hour))

            if forecast_origin < earliest_origin or forecast_origin > latest_ts:
                st.error(f"Origin must fall between `{earliest_origin:%Y-%m-%d %H:%M}` and `{latest_ts:%Y-%m-%d %H:%M}`.")

        st.divider()
        st.markdown(
            f"""
            <div class="info-panel">
                <h4>System Metadata</h4>
                <p>
                    <strong>State:</strong> Madhya Pradesh<br>
                    <strong>Source:</strong> ICED, NITI Aayog<br>
                    <strong>Latest Actual:</strong> <code>{latest_ts:%Y-%m-%d %H:%M}</code><br>
                    <strong>Model:</strong> Improved GBR (11 features)<br>
                    <strong>Test MAE / MAPE:</strong> 330.60 MW / 3.08%
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    tab_overview, tab_forecast, tab_history, tab_perf = st.tabs(
        [
            "📘 Overview",
            "⚡ Next 24-Hour Forecast",
            "📈 Historical Demand",
            "🏆 Model Performance",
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

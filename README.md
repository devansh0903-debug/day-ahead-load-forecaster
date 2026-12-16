# Day-Ahead Electricity Load Forecasting Using Machine Learning

An end-to-end academic machine learning project for **single-origin 24-hour day-ahead electricity demand forecasting** in **Madhya Pradesh (MP)**, built with Python, Scikit-learn (`GradientBoostingRegressor`), Plotly, and Streamlit using official historical hourly demand data from the **India Climate and Energy Dashboard (ICED), NITI Aayog**.

---

## 1. Project Overview

### Problem Statement
Electricity grids must balance generation and consumption continuously in real time. Because electricity cannot be stored economically at full grid scale, utilities and system operators rely on accurate short-term demand forecasts to schedule power plants, manage transmission constraints, avoid supply shortfalls, and minimize reserve generation costs.

### Objective
Given historical hourly electricity demand up to a single common forecast issue time (**forecast origin** $T$), predict the next **24 hours** of electricity demand ($T + 1$ through $T + 24$, in **MW**) for **Madhya Pradesh**.

### Why Day-Ahead Forecasting Matters
- **Unit commitment & dispatch planning:** Utilities commit thermal, hydro, and contracted generation capacity 24 hours in advance.
- **Peak-load readiness:** Identifying expected peak-demand hours helps operators prepare peaking reserves and prevent grid instability.
- **Power market procurement:** Distribution utilities purchase day-ahead power blocks based on 24-hour hourly load schedules.

---

## 2. Technology Stack

- **Programming Language:** Python
- **Data Processing & Numerical Computing:** Pandas, NumPy, OpenPyXL
- **Exploratory Visualization:** Matplotlib, Seaborn
- **Machine Learning & Evaluation:** Scikit-learn (`GradientBoostingRegressor`, MAE, RMSE, MAPE)
- **Interactive Dashboard & Charts:** Streamlit, Plotly
- **Experimentation & Documentation:** Jupyter Notebook
- **Version Control:** Git and GitHub

---

## 3. Data Source

- **Primary Source:** **India Climate and Energy Dashboard (ICED)**, **NITI Aayog** — [https://iced.niti.gov.in/](https://iced.niti.gov.in/)
- **Raw Datasets:** Three yearly Excel files stored in `data/raw/`:
  - `data/raw/demand_2023.xlsx`
  - `data/raw/demand_2024.xlsx`
  - `data/raw/demand_2025.xlsx`
- **Columns in Each Raw Sheet (`Yearly Demand Profile`):**
  - `State`: State and year label (e.g., `"Madhya Pradesh - 2023"`, `"Maharashtra - 2023"`), plus 4 trailing copyright/URL/disclaimer footer rows at the bottom of each sheet.
  - `Date`: Date and 12-hour timestamp label without year (e.g., `"01-Jan 12am"`).
  - `Hourly Demand Met (in MW)`: Hourly electricity demand met in megawatts (`MW`).
- **Madhya Pradesh Selection:** Records were filtered strictly to rows where `State` begins with `"Madhya Pradesh"`, excluding Maharashtra records and the trailing footer rows. This yielded **26,304 continuous hourly observations**:
  - `2023`: `8,760` hours (365 days × 24)
  - `2024`: `8,784` hours (366 leap-year days × 24, including all 24 hours of `2024-02-29`)
  - `2025`: `8,760` hours (365 days × 24)
- **Temporal Coverage:** The available historical hourly dataset spans **`2023-01-01 00:00:00` through `2025-12-31 23:00:00`** (31 December 2025). This dataset is **historical**, not live or updated through 2026.

> **Source Attribution & ICED Data Reliability Disclaimer:**  
> Data sourced from the India Climate and Energy Dashboard (ICED), NITI Aayog (`https://iced.niti.gov.in/`). Per the ICED source notice: information on the platform is mainly taken from official sources, though in some cases assumptions or derived values are used. While believed to be reliable and comprehensive, NITI Aayog ICED does not guarantee accuracy in all respects and accepts no liability for consequences resulting from the use of this data.

---

## 4. Project Workflow and Completed Modules

### Module 1 – Data Exploration and Preprocessing (`notebooks/01_data_exploration.ipynb`)
- Loaded all three yearly Excel files (`2023`, `2024`, `2025`) while preserving the raw files unchanged.
- Filtered strictly for Madhya Pradesh records and excluded Maharashtra and non-data footer rows.
- Extracted the year from `State`, parsed `Date` (`%Y %d-%b %I%p`), sorted chronologically, and renamed columns to `timestamp` and `demand_mw`.
- Verified **0 missing values**, **0 duplicate timestamps/rows**, complete **1-hour continuity** (`26,304` hours), and full 2024 leap-year coverage.
- Conducted EDA (descriptive statistics, overall trend with 7-day rolling mean, hour-of-day profile, monthly averages, distribution histogram, and monthly boxplots).
- Saved cleaned output to `data/processed/mp_hourly_demand.csv`.

### Module 2 – Feature Engineering (`notebooks/02_feature_engineering.ipynb`)
- Engineered five calendar features from `timestamp`: `hour`, `day`, `day_of_week`, `month`, and `is_weekend`.
- Engineered four 24-hour-ahead safe historical features: `lag_24`, `lag_48`, `lag_168`, and `rolling_mean_24` (mean of the 24 hours ending at $t - 24$).
- Verified programmatically that no observations after $t - 24$ were used and explained why random train/test splitting leaks future data in time series.
- Removed only the initial `168` rows lacking complete 7-day lag history (`26,304` → `26,136` rows) without fabricating missing values.
- Saved engineered rolling features to `data/processed/mp_hourly_features.csv`.

### Module 3 – Day-Ahead Training Dataset (`notebooks/03_day_ahead_training_data.ipynb`)
- Audited `mp_hourly_features.csv` and demonstrated why rolling target-relative lags (`t - 24` per hour) do not directly match a **single-origin 24-hour dashboard forecast**, where all 24 horizons ($T + 1$ through $T + 24$) are issued simultaneously from one common forecast origin $T$.
- Constructed supervised multi-horizon examples pairing each forecast origin $T$ with `horizon` (`1`–`24`) and `target_timestamp` ($T + h$), using only origin-anchored demand features ($\le T$) and known target calendar attributes.
- Implemented a chronological **80:20 train/test split grouped by `forecast_origin`**, then **purged `23` boundary-crossing training origins** (`552` rows from `2025-05-26 10:00` to `2025-05-27 08:00`) whose 24-hour target windows extended past the test boundary (`2025-05-27 09:00:00`).
- Enforced $\max(\text{train target\_timestamp}) \le \min(\text{test forecast\_origin})$ (`2025-05-27 09:00:00 <= 2025-05-27 09:00:00`), retaining `20,866` training origins (`500,784` rows) and `5,223` test origins (`125,352` rows) = `26,089` origins (`626,136` rows).
- Saved `data/processed/mp_day_ahead_training.csv` locally (ignored from standard Git via `.gitignore` due to its `~69.9 MB` size).

### Module 4 – Baseline and Original Gradient Boosting (`notebooks/04_model_training.ipynb`)
- Built a leak-free **Same-Hour-Previous-Day Baseline** predicting `actual_demand(target_timestamp - 24 hours)`, verified so `target_timestamp - 24h <= forecast_origin` on every row.
- Trained the **Original Gradient Boosting Regressor** (`sklearn.ensemble.GradientBoostingRegressor`, `n_estimators=150`, `learning_rate=0.08`, `max_depth=5`, `subsample=0.8`, `random_state=42`) on the 10 origin-anchored/calendar features.
- Evaluated both models on identical `125,352` holdout test rows across overall metrics and horizons `1`–`24`, saving `models/gradient_boosting_model.pkl`, `reports/model_evaluation.csv`, and `reports/horizon_evaluation.csv`.

### Module 5 – Improved Gradient Boosting (`notebooks/05_improved_model_training.ipynb`)
- Identified why the original GBR trailed the baseline: its origin-anchored features lacked the previous day's load at the specific target hour for horizons `1`–`23`.
- Added **`demand_same_hour_previous_day`** (`actual_demand(target_timestamp - 24 hours)`), verified leak-free (`target_timestamp - 24h <= forecast_origin`) for all rows.
- Trained the **Improved Gradient Boosting Regressor** using the exact **11 model features** in training order:
  1. `demand_at_t`
  2. `demand_at_t_minus_24`
  3. `demand_at_t_minus_48`
  4. `demand_at_t_minus_168`
  5. `rolling_mean_24_at_t`
  6. `target_hour`
  7. `target_day_of_week`
  8. `target_month`
  9. `target_is_weekend`
  10. `horizon`
  11. `demand_same_hour_previous_day`
- Evaluated all three approaches on identical test rows overall and by horizon (`1`–`24`), saving `models/improved_gradient_boosting_model.pkl`, `reports/three_model_comparison.csv`, and `reports/improved_horizon_evaluation.csv`.

### Module 6 – Interactive Streamlit Dashboard (`dashboard/`)
Implemented across `dashboard/app.py`, `dashboard/forecasting.py`, and `dashboard/charts.py` with four interactive tabs:
1. **Overview:** Project title, Madhya Pradesh electricity-demand context, dataset coverage (`2023-01-01` to `2025-12-31`), trained model details, and the exact 11 input features in order.
2. **Next 24-Hour Forecast & Insights:** Generates 24 hourly predictions (in `MW`) from either the default **Latest Historical-Origin Forecast (`2025-12-31 23:00:00`)** or a custom **Historical Backtest** origin, displaying interactive Plotly charts with an expected peak-demand hour highlight, forecast summary metrics (predicted maximum, minimum, average, and peak hour), 24-hour prediction table, and an expandable leak-free feature inspector.
3. **Historical Demand:** Interactive date-range picker (`2023-01-01` to `2025-12-31`), summary metrics, and Plotly charts toggling between daily summary trends (mean/peak/minimum) and hourly demand.
4. **Model Performance:** Displays the three-model comparison table (`MAE`, `RMSE`, `MAPE`), side-by-side Plotly bar charts, and an interactive horizon-wise (`1`–`24`) error comparison chart.

---

## 5. Final Model Evaluation

Evaluated on **125,352 identical holdout test rows** (`5,223` unseen forecast origins from `2025-05-27 09:00` to `2025-12-30 23:00`) using the corrected purged chronological split:

| Model | MAE (MW) | RMSE (MW) | MAPE |
|---|---:|---:|---:|
| Same-Hour-Previous-Day Baseline | 371.99 | 485.88 | 3.52% |
| Original Gradient Boosting | 522.83 | 684.32 | 4.83% |
| Improved Gradient Boosting | 330.60 | 447.49 | 3.08% |

- **Key Takeaway:** The **Improved Gradient Boosting** model outperforms both the baseline (`-41.39 MW` / `-11.1%` MAE, `-38.39 MW` RMSE, `-0.44` percentage points MAPE) and the original Gradient Boosting model (`-192.23 MW` / `-36.8%` MAE). By contrast, the **Original Gradient Boosting** model does **not** beat the baseline because its 10 origin-fixed features lacked the target hour's same-hour previous-day demand anchor (`demand_same_hour_previous_day`).

---

## 6. Project Structure

```text
day-ahead-load-forecaster/
├── dashboard/
│   ├── app.py                              # Main Streamlit dashboard entry point
│   ├── charts.py                           # Interactive Plotly chart builders
│   └── forecasting.py                      # Cached loaders, leak-free 11-feature builder, inference
├── data/
│   ├── raw/
│   │   ├── demand_2023.xlsx                # Raw ICED NITI Aayog 2023 demand data
│   │   ├── demand_2024.xlsx                # Raw ICED NITI Aayog 2024 demand data
│   │   └── demand_2025.xlsx                # Raw ICED NITI Aayog 2025 demand data
│   └── processed/
│       ├── mp_hourly_demand.csv            # Cleaned MP hourly series (26,304 rows)
│       ├── mp_hourly_features.csv          # Rolling target-relative features (26,136 rows)
│       └── mp_day_ahead_training.csv       # Single-origin training set (626,136 rows; gitignored, generated by Notebook 03)
├── models/
│   ├── gradient_boosting_model.pkl         # Original 10-feature Gradient Boosting Regressor
│   └── improved_gradient_boosting_model.pkl# Improved 11-feature Gradient Boosting Regressor
├── notebooks/
│   ├── 01_data_exploration.ipynb           # Module 1: Data loading, MP filtering, quality checks, EDA
│   ├── 02_feature_engineering.ipynb        # Module 2: Calendar & lag features, leakage checks
│   ├── 03_day_ahead_training_data.ipynb    # Module 3: Single-origin audit, split purge, training CSV
│   ├── 04_model_training.ipynb             # Module 4: Baseline vs. Original GBR
│   └── 05_improved_model_training.ipynb    # Module 5: Three-model evaluation & horizon analysis
├── reports/
│   ├── model_evaluation.csv                # Module 4 overall evaluation report
│   ├── horizon_evaluation.csv              # Module 4 horizon-wise (1–24) metrics
│   ├── three_model_comparison.csv          # Module 5 overall three-model comparison
│   └── improved_horizon_evaluation.csv     # Module 5 horizon-wise (1–24) comparison
├── src/                                    # Reserved for future modular Python source scripts
├── tests/                                  # Reserved for future automated tests
├── .gitignore
├── README.md
└── requirements.txt
```

---

## 7. Installation Instructions (Windows PowerShell)

1. **Clone the repository**
   ```powershell
   git clone <your-repository-url>
   cd day-ahead-load-forecaster
   ```

2. **Create a virtual environment**
   ```powershell
   python -m venv .venv
   ```

3. **Activate the virtual environment**
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

4. **Install project dependencies**
   ```powershell
   pip install -r requirements.txt
   ```

5. **Launch Jupyter Notebook** *(optional, to inspect or rerun Modules 1–5; Notebook 03 regenerates `data/processed/mp_day_ahead_training.csv` locally)*
   ```powershell
   jupyter notebook
   ```

6. **Run the Streamlit dashboard**
   ```powershell
   streamlit run dashboard/app.py
   ```

---

## 8. Current Limitations

- **Historical Data Cutoff:** The available Madhya Pradesh hourly demand dataset ends on **31 December 2025 (`2025-12-31 23:00:00`)**.
- **Historical-Origin Default Forecast:** The dashboard's default forecast uses `2025-12-31 23:00:00` as its forecast origin (predicting `2026-01-01 00:00`–`23:00`). It is strictly a **historical-origin forecast**, not a live December 2026 forecast.
- **Unverifiable Beyond Dataset Horizon:** Actual future demand after `2025-12-31 23:00:00` cannot be verified or backtested against ground truth using the current dataset.
- **Data Dependency for Live Use:** Producing genuine current day-ahead forecasts requires ingesting updated official Madhya Pradesh hourly electricity demand records.

---

## 9. Future Scope

- **Ingesting Updated Official Data:** Integrating newer official Madhya Pradesh hourly demand releases from ICED (NITI Aayog) or MP SLDC feeds.
- **Periodic Retraining & Validation:** Retraining and validating forecasting models on recent observations to track load growth and seasonal shifts.
- **Improving Forecasting Accuracy:** Incorporating weather features (temperature, humidity, rainfall), public holiday indicators, and comparative testing of additional gradient-boosted or sequence models.
- **Current Day-Ahead Workflow:** Automating scheduled ingestion, validation, inference, and monitoring for a genuinely current operational day-ahead forecasting pipeline.

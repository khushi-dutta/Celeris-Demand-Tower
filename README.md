# Celeris Automobili Industrial — Demand Forecasting & Planning Control Tower

End-to-end demand forecasting, data quality auditing, anomaly & stockout reconstruction, macroeconomic driver analysis, hierarchical forecasting, and interactive S&OP Control Tower dashboard for Celeris Automobili Industrial (600 SKUs across 7 product families and 6 global regions, forecasting **2026-11 → 2028-05**).

---

## Project Structure

```
.
├── app.py                      # Streamlit Planning Control Tower (5 required + 7 optional views)
├── run_pipeline.py             # One-command end-to-end execution script
├── requirements.txt            # Python dependencies
├── src/
│   ├── config.py               # Canonical constants, paths, schemas
│   ├── utils.py                # Fast vectorized date, SKU, region, channel, customer normalizers
│   ├── cleaning.py             # Workstream 1: Raw data cleaning & data_quality_report.json
│   ├── anomalies.py            # Workstream 2: Anomaly register, unlisted stockouts & behavioral shifts
│   ├── features.py             # Workstream 3: Intermittency (ADI/CV²), macro lead-lag & stability, EV shift
│   └── forecasting.py          # Workstream 4: Baselines, SBA, Global LightGBM, P10/P50/P90 & reconciliation
├── tests/
│   └── test_pipeline.py        # Automated pytest verification suite
├── student_data/               # Raw input CSV files
└── outputs/                    # Generated pipeline artifacts, submission.csv & reports
```

---

## Setup & Execution

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Full End-to-End Pipeline (One Command)
```bash
python run_pipeline.py
```
This cleans all raw files, generates `outputs/data_quality_report.json`, reconstructs unconstrained demand (`outputs/train_enriched.csv`), builds the anomaly & behavioral shift registers (`outputs/anomaly_register.csv`, `outputs/behavioral_shifts.csv`), computes macro lead-lag & stability diagnostics, runs a 2-fold 19-month rolling-origin backtest, trains the Global LightGBM + SBA hybrid & quantile models (`P10`/`P50`/`P90`), handles new launches (`Replaces_SKU`) and EOL constraints, reconciles forecasts across the hierarchy, and outputs `outputs/submission.csv`.

### 3. Run Automated Tests
```bash
pytest -v
```

### 4. Launch the Interactive Control Tower Dashboard
```bash
streamlit run app.py
```
Open the local URL printed by Streamlit (typically `http://localhost:8501`). All dashboard charts and KPIs are read dynamically from `outputs/` and support shared global filtering across **Product Family**, **SKU_ID**, **Region**, **Sales Channel**, and **Customer**.

---

## Key Methodological Highlights

1. **Data Cleaning & Reconciliation (`src/cleaning.py`)**:
   - Standardizes mixed date formats (`YYYY/MM`, `MMM YYYY`, `DD-MM-YYYY`, etc.), corrects `2062-MM` year transpositions using `Load_Timestamp` and `Year`, and enforces `Date` as authoritative.
   - Deduplicates repeated `Record_ID` entries keeping the latest `Load_Timestamp`.
   - Normalizes malformed `SKU_ID`s to `FAM-NNN`, standardizes `Region` (6), `Sales_Channel` (4), and `Customer_Name` (12), and deterministically imputes missing `Region`s.
   - Recovers canonical per-`(SKU_ID, Year, Surcharge)` USD prices to resolve `0.00`, `100x` cents, `10x` decimal, and `0.89x` EUR currency errors; reconciles `Units_Sold × Unit_Price_USD = Revenue_USD`; resolves negative sign-flips, `10x/100x` unit scale errors, ERP migration gaps (`2023-03..2023-05` Latin America), and missing internal months (Rule 3).
   - Fixes `macro_indicators.csv` (`2019` `Auto_Production_YoY_Pct` scale `×100`, `2023-05` `ISM_Manufacturing_PMI = 4.79 → 47.9`, duplicate `2022-06`, and 5 isolated missing values).

2. **Anomaly Detection & Unconstrained Demand (`src/anomalies.py`)**:
   - Uses `Requested_Units` from `inventory_stockouts.csv` for known stockouts and detects unlisted stockouts during the semiconductor shortage (`EV-019`) and Red Sea export disruption (`EV-039`) by comparing against clean local rolling baselines.
   - Separates **Data Errors**, **Supply Constraints**, **Real Business Events** (COVID-19 lockdowns, pre-hike early buying ahead of Jan 2023 `9%` price increase, Nexon Europe strike, Helios India capacity expansion), **Master Data Contradictions** (`BSS-018` pre-launch sales), and **Behavioral Shifts** (ordering-cycle changes, customer switches, lost/dormant accounts).

3. **Drivers & Forecasting (`src/features.py`, `src/forecasting.py`)**:
   - Syntetos-Boylan (`ADI` vs `CV²`) intermittency segmentation, macro lead-lag cross-correlations (`0–6` months) with split-half temporal stability classification (`2019–2022` vs `2023–2026`), and EV adoption × powertrain interactions.
   - 19-month rolling-origin backtesting (`2023-09` & `2025-03` cutoffs) comparing **Seasonal Naive** (`41.24%` WAPE), **Moving Average (6M)** (`44.98%` WAPE), **SBA Intermittent** (`43.33%` WAPE), **Hybrid (LGBM + SBA)** (`32.97%` WAPE), and **Direct Multi-Origin Global LightGBM (`L1 + Tweedie`)** (**32.30% WAPE** at `SKU × Region × Month`, **19.84% WAPE / 80.16% acc** at `SKU × Month`, **9.56% WAPE / 90.44% acc** at `Region × Month`, and **8.62% WAPE / 91.38% acc** at `Global Total × Month`).
   - New-launch demand transfer via `Replaces_SKU` (`PMP-020`, `PTC-029`, `THM-012`) using empirical replacement ramp curves, strict EOL zero enforcement, horizon-calibrated `P10/P50/P90` uncertainty intervals, and exact integer hierarchical reconciliation (`hierarchy_reconciliation_max_diff = 0`).

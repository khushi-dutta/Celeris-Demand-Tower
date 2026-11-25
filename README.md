# Celeris Automobili Industrial — Demand Forecasting & Planning Control Tower

An end-to-end, production-tested demand forecasting, data-quality auditing, anomaly reconstruction, macroeconomic driver analysis, and interactive S&OP Control Tower solution for **Celeris Automobili Industrial** (~600 SKUs, 7 product families, 6 global regions, 4 sales channels, 12 OEM/tier-1 customers), forecasting unconstrained monthly demand across **November 2026 – May 2028 (19 months)**.

---

## System Architecture

```mermaid
flowchart TD
    subgraph RAW["1. Raw ERP & External Data (student_data/)"]
        R1["train.csv (248,248 rows)"]
        R2["test.csv (58,219 rows)"]
        R3["macro_indicators.csv (114 rows)"]
        R4["sku_master.csv (601 SKUs)"]
        R5["events_calendar.csv (68 events)"]
        R6["inventory_stockouts.csv (5,830 rows)"]
    end

    subgraph W1["2. Workstream 1: Data Cleaning & Quality Gate (src/cleaning.py)"]
        C1["Date/Year/Month & SKU_ID Normalization"]
        C2["Canonical Region/Channel/Customer Mapping & Region Imputation"]
        C3["Record_ID Dedup (Latest Load_Timestamp)"]
        C4["Canonical USD Pricing & Units × Price = Revenue Reconciliation"]
        C5["Missing Internal Rows Insertion (Rule 3) & Macro Scale/NaN Fixes"]
        C6["outputs/data_quality_report.json"]
    end

    subgraph W2["3. Workstream 2: Anomaly & Unconstrained Demand (src/anomalies.py)"]
        A1["Known Stockout Replacement (Requested_Units)"]
        A2["Unlisted Stockout Inference (EV-019 Semiconductor / EV-039 Red Sea)"]
        A3["MAD-Z Outlier & Event Classification (COVID, Early Buying, Strikes, Capacity)"]
        A4["Behavioral Shifts (Ordering Cycles, Customer Switches, Lost Accounts)"]
        A5["outputs/train_enriched.csv & anomaly_register.csv"]
    end

    subgraph W3["4. Workstream 3: Drivers, Intermittency & Macro Stability (src/features.py)"]
        F1["Syntetos-Boylan Segmentation (ADI vs CV²)"]
        F2["Family × Macro Lead-Lag Cross-Correlation (0–6m)"]
        F3["Regime Stability Split-Half Test (2019–22 vs 2023–26) & EV Shift"]
        F4["Zero-Leakage Rolling-Origin Anchors & P2/P3/P4 Cycle Phases"]
    end

    subgraph W4["5. Workstream 4: Forecasting, Uncertainty & Reconciliation (src/forecasting.py)"]
        M1["2-Fold 19M Rolling-Origin Backtest (Seasonal Naive, MA6, SBA, LightGBM, Hybrid)"]
        M2["Direct Multi-Origin Global LightGBM (0.70 L1 + 0.30 Tweedie)"]
        M3["Cold-Start Launches (Replaces_SKU Ramp) & Strict EOL=0"]
        M4["Conformal + Quantile P10 / P50 / P90 Calibration"]
        M5["Top-Down Ridge + Exact Integer Largest-Remainder Reconciliation"]
        M6["outputs/submission.csv & forecast_detailed.csv"]
    end

    subgraph W5["6. Workstream 5: Planning Control Tower (app.py + tests/)"]
        D1["Streamlit 12-View Interactive Control Tower (5 Required + 7 Optional)"]
        D2["Shared Global Filters (Family, SKU, Region, Channel, Customer)"]
        D3["Automated pytest Verification Suite (tests/test_pipeline.py)"]
    end

    RAW --> W1 --> W2 --> W3 --> W4 --> W5
```

---

## Repository Structure

```
.
├── app.py                              # 12-view Streamlit Control Tower (reads dynamically from outputs/)
├── run_pipeline.py                     # One-command end-to-end execution pipeline
├── requirements.txt                    # Python package requirements
├── pytest.ini                          # Pytest path & discovery config
├── .streamlit/config.toml              # Dashboard theme & headless configuration
├── Problem_Statement_Extended (4)07778b5.pdf
├── src/
│   ├── __init__.py
│   ├── config.py                       # Canonical schemas, regions, channels, customers, horizons
│   ├── utils.py                        # Fast unique-mapped date, SKU, region, channel, customer normalizers
│   ├── cleaning.py                     # Workstream 1: Cleaning, reconciliation & JSON quality report
│   ├── anomalies.py                    # Workstream 2: Stockout reconstruction, anomaly register & shifts
│   ├── features.py                     # Workstream 3: ADI/CV², macro lead-lag & stability, EV shift, events
│   └── forecasting.py                  # Workstream 4: Backtesting, Direct LGBM, P10/P50/P90 & reconciliation
├── tests/
│   └── test_pipeline.py                # Automated pytest verification suite
├── student_data/                       # Raw input CSV files
└── outputs/                            # Generated datasets, reports, backtests & submission.csv
```

---

## Quickstart & Commands

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the One-Command Pipeline
```bash
python run_pipeline.py
```
Optional flag if cleaned/feature files already exist and you only want to re-run forecasting:
```bash
python run_pipeline.py --skip-cleaning
```

### 3. Run Automated Verification Tests
```bash
pytest -v
```

### 4. Launch the Control Tower Dashboard
```bash
streamlit run app.py
```
Open `http://localhost:8501` in your browser. All charts, KPIs, and tables are dynamically read from `outputs/`.

---

## Technical Deep Dive by Workstream (Core · Advanced · Expert)

### Workstream 1 — Data Cleaning & Quality Gate (`src/cleaning.py`)
Every raw anomaly is logged in the machine-readable [outputs/data_quality_report.json](outputs/data_quality_report.json):

| File | Issue Category | Rows / Cells Fixed | Resolution Strategy |
|---|---|---:|---|
| `train.csv` | Non-standard `Date` formats (`YYYY/MM`, `MMM YYYY`, `MM-YYYY`) | 9,967 | Parsed to canonical `YYYY-MM` |
| `train.csv` | Transposed year `2062-MM` typos | 30 | Corrected to `2026-MM` via `Year` & `Load_Timestamp` |
| `train.csv` | `Year` / `Month` disagreement with `Date` | 246 | Recomputed strictly from authoritative `Date` |
| `train.csv` | Duplicate `Record_ID` loads | 3,682 | Deduplicated keeping latest `Load_Timestamp` |
| `train.csv` | Malformed `SKU_ID` (`bss_32`, `ELA062`, spaces) | 3,741 | Standardized to `[A-Z]{3}-NNN` (`100%` match to `sku_master`) |
| `train.csv` | Missing `Product_Family` / `SKU_Description` | 1,252 / 996 | Backfilled from `sku_master.csv` |
| `train.csv` | Inconsistent `Region` / `Sales_Channel` / `Customer_Name` | 5,992 / 3,745 / 2,490 | Mapped to 6 regions, 4 channels, 12 canonical customers |
| `train.csv` | Missing `Region` values | 942 | Deduced via `(Date, SKU_ID)` missing region & customer footprint (`0` nulls left) |
| `train.csv` | Negative `Units_Sold` (sign-flips) | 491 | Verified against negative revenue & series scale; flipped to positive |
| `train.csv` | Price errors (`0.00`, `100x` cents, `10x`, `0.89x` EUR) | 295 / 614 / 385 / 498 | Restored exact per-`(SKU_ID, Year, Surcharge)` USD price |
| `train.csv` | `Units_Sold` recovered from `Revenue / Price` or `0` | 2,545 / 619 | Exact reconciliation using canonical USD price |
| `train.csv` | `10x`/`100x` unit & revenue scale errors + digit typos | 358 + 820 + 1,105 | Disambiguated against series median & canonical price |
| `train.csv` | ERP migration missing units (`2023-03..05` LATAM) + missing internal rows | 380 + 972 | Inserted explicit grid rows (Rule 3) & baseline-interpolated |
| `macro_indicators.csv` | 2019 `Auto_Production_YoY_Pct` decimal scale, `2023-05` PMI `4.79`, dup `2022-06`, 5 NaNs | 12 + 1 + 1 + 5 | Rescaled `×100`, fixed PMI `×10 → 47.9`, averaged dup, interpolated (`0` nulls) |

Net result: `train.csv` cleaned from **248,248** raw rows to **245,538** unique `(Date, SKU_ID, Region)` rows with `0` nulls and exact `Units × Price = Revenue`.

---

### Workstream 2 — Anomaly Detection & Unconstrained Demand (`src/anomalies.py`)
- **Known Stockouts (`5,830` records)**: Replaced supply-constrained `Units_Sold` with `Requested_Units` from `inventory_stockouts.csv` (verified supply balance equation error `= 0.0`).
- **Inferred Unlisted Stockouts (`15,656` records)**: Identified severe under-shipments (`< 70%` of clean baseline) during `EV-019` (Semiconductor Allocation) and `EV-039` (Red Sea Export Disruption), plus sharp dips followed by backorder rebounds. Reconstructed **870,853 total unmet units**.
- **Anomaly Register (`40,482` flagged events)** in [outputs/anomaly_register.csv](outputs/anomaly_register.csv): Separates **Data Errors** (fixed), **Supply Constraints** (unconstrained demand restored), **Real Business Events** (`COVID-19` lockdowns, `EV-030` pre-hike early buying & post-hike trough, `EV-038` Nexon strike, `EV-052` Helios India permanent second line, statistical one-off spikes), and **Master Data Contradictions** (16 `BSS-018` pre-launch transactions).
- **Behavioral Shifts (`110` detected)** in [outputs/behavioral_shifts.csv](outputs/behavioral_shifts.csv):
  - **57** Ordering-cycle changes (e.g., monthly → bi-monthly / quarterly)
  - **37** Customer switches (with pre/post mean comparison)
  - **16** Lost / dormant accounts (`≥ 6` trailing zero months through `2026-10` on active SKUs)

---

### Workstream 3 — Drivers, Intermittency & Macro Stability (`src/features.py`)
- **Syntetos-Boylan Intermittency (`3,083` series)**: **2,539 Smooth** (`ADI < 1.32, CV² < 0.49`), **399 Intermittent**, **123 Erratic**, **22 Lumpy**.
- **Macro Lead-Lag & Stability (`392` family-indicator-lag pairs)**:
  - Split-half stability (`2019–2022` vs `2023–2026`): **14 Stable**, **16 Lag-Shifted**, **26 Sign-Flip / Regime Shift**.
- **EV Structural Transition** ([outputs/ev_shift_analysis.json](outputs/ev_shift_analysis.json)):
  - EV SKU demand correlates at **`r = +0.9598`** with `EV_Adoption_Index`, while ICE-only SKU demand correlates at **`r = -0.7283`**.
- **Ordering-Cycle & Anchor Features**: Empirical Bayes calendar-month seasonality (`anc_month_eb`, `anc_month_nz`), `P2`/`P3`/`P4` modular cycle-phase anchors (`Time_Index % 2, 3, 4`), `lag_12`/`lag_24` anchors, and future calendar/event flags (`EV-059`, `EV-065`, `EV-062` Orion shutdown, Lunar New Year, Ramadan, NA/EU summer shutdowns).

---

### Workstream 4 — Forecasting Architecture, Backtesting & Reconciliation (`src/forecasting.py`)

#### Modeling Design
1. **Why Direct Multi-Origin Horizon-Aware ML**: Recursive multi-step trees accumulate drift over 19 months (`-10.09%` bias at `H13–H19`). Training across rolling anchor origins (`step = 3` months) with zero-leakage anchor features (`<= anchor_t`) + explicit `Horizon` (`1..19`) + known future macro/events eliminates recursive drift and aligns training and inference distributions.
2. **Ensemble**: `0.70 × LightGBM (regression_l1) + 0.30 × LightGBM (tweedie, p=1.35)` benchmarked against **Seasonal Naive**, **Moving Average (6M)**, **SBA Intermittent**, and **Hybrid (LGBM + SBA)**.
3. **Cold-Start Launches & EOL**: Empirical replacement ramp curve learned from 6 historical pairs (`0.177 → 0.456 → 0.766 → 0.792 → 0.822 → 1.030` across months `0..5+`) transferred to `PMP-020`, `PTC-029`, and `THM-012` via `Replaces_SKU`; strict `0` enforced after `EOL_Date` (`PMP-003`, `PTC-005`, `THM-001`) and before `Launch_Date`.
4. **Uncertainty & Exact Reconciliation**: Quantile LightGBM (`Q10`, `Q50`, `Q90`) blended with horizon-calibrated out-of-sample conformal residuals (`P10 ≤ P50 ≤ P90`), reconciled to a macro-trend top-down Ridge model using largest-remainder integer rounding (`hierarchy_reconciliation_max_diff = 0`).

#### Verified 2-Fold 19-Month Rolling-Origin Backtest Results (`2023-09` & `2025-03` Cutoffs)

| Model | Avg WAPE (%) | Accuracy (`1 - WAPE`) | Avg Bias (%) | Fold 1 WAPE | Fold 2 WAPE |
|---|---:|---:|---:|---:|---:|
| **Global LightGBM (Direct)** | **32.30%** | **67.70%** | `-3.71%` | **32.04%** | **32.55%** |
| Hybrid (LGBM + SBA) | 32.97% | 67.03% | `-3.87%` | 32.79% | 33.15% |
| Seasonal Naive (`t - 12`) | 41.24% | 58.76% | `-2.44%` | 41.97% | 40.52% |
| SBA Intermittent | 43.33% | 56.67% | `-10.69%` | 44.26% | 42.40% |
| Moving Average (6M) | 44.98% | 55.02% | `-0.81%` | 44.98% | 44.99% |

#### Accuracy Across Hierarchy Levels (`Global LightGBM`)

| Aggregation Grain | WAPE (%) | Accuracy (`1 - WAPE`) | Seasonal Naive Accuracy |
|---|---:|---:|---:|
| **Global Total × Month** | **8.62%** | **91.38%** | 90.84% |
| **Region × Month** | **9.56%** | **90.44%** | 90.37% |
| **Product Family × Month** | **9.86%** | **90.14%** | 88.69% |
| **Family × Region × Month** | **11.30%** | **88.70%** | 87.24% |
| **SKU × Month (Global SKU)** | **19.84%** | **80.16%** | 74.43% |
| **SKU × Region × Month (Row Grain)** | **32.30%** | **67.70%** | 58.75% |

#### Submission Summary ([outputs/submission.csv](outputs/submission.csv))
- **Rows**: `58,219` (exact `test.csv` key alignment, `0` nulls, non-negative integers)
- **19-Month Total Forecast**: **2,940,636 units** (P50) | **1,645,486** (P10) – **4,596,969** (P90)
- **19-Month Forecast Revenue (P50)**: **\$2,656.49M**
- **Hierarchy Reconciliation Max Error**: **`0`**

---

### Workstream 5 — Interactive Control Tower Dashboard (`app.py`)
Single unified Streamlit application with persistent shared filters (**Product Family**, **SKU_ID**, **Region**, **Sales Channel**, **Customer**) and **12 views** (all 5 required + all 7 optional):

1. **Executive Overview (Both)**: Continuous History → Forecast timeline (`Units` & `Revenue USD`), P10–P90 bands, Family/Region/Channel mix.
2. **Data Health (Training)**: Issue breakdown by file & type, before-vs-after cleaning scorecard.
3. **Demand Explorer (Training)**: Hierarchy drill-down, seasonality heatmap, `ADI` vs `CV²` intermittency scatter.
4. **Anomaly Monitor (Training)**: Flagged points on time series, Anomaly Register, Behavioral Shifts.
5. **Forecast & Accuracy (Prediction)**: Model comparison, horizon (`1–19`) WAPE curve, Multi-Level Hierarchy Accuracy Ladder, Family/Region accuracy tables, Actuals vs Backtest vs Forecast timeline.
6. **Macro Lead/Lag & EV Shift (Optional)**: Family lead/lag correlation heatmaps, temporal stability table, EV vs ICE trajectory.
7. **What-If Scenario Simulator (Optional)**: Interactive sliders for `ISM PMI Δ`, `New Vehicle Orders Δ`, `EV Adoption Δ`, and `Price Surcharge %`.
8. **Procurement Plan P90 (Optional)**: Monthly P50 base vs P90 safety-buffer schedule.
9. **Lifecycle & Launches (Optional)**: EOL transitions & `Replaces_SKU` curves (`PMP-003→PMP-020`, `PTC-005→PTC-029`, `THM-001→THM-012`).
10. **Stockouts & Lost Sales (Optional)**: Known vs inferred unlisted stockouts and root-cause lost units.
11. **Planner Exception List (Optional)**: Dormant accounts, ordering-cycle changes, customer switches, forecast events, high-spread SKUs.
12. **Data & Report Download (Optional)**: One-click export of `submission.csv`, `forecast_detailed.csv`, `anomaly_register.csv`, `behavioral_shifts.csv`, `backtest_metrics.csv`, `macro_lead_lag_analysis.csv`, and `data_quality_report.json`.

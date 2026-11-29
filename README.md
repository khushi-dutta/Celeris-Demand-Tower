# Celeris Automobili Industrial — Demand Forecasting & Planning Control Tower

An end-to-end demand forecasting, data-quality auditing, anomaly reconstruction, macroeconomic driver analysis, and interactive S&OP Control Tower solution for **Celeris Automobili Industrial** (~600 SKUs, 7 product families, 6 global regions, 4 sales channels, 12 OEM/tier-1 customers), forecasting unconstrained monthly demand across **November 2026 – May 2028 (19 months)**.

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
        C2["Group-Local Channel/Customer Fill & Provenance-Tracked Region Imputation"]
        C3["Record_ID Dedup (Latest Load_Timestamp)"]
        C4["Canonical USD Pricing & Validated Sign-Flip / Units × Price Reconciliation"]
        C5["Lifecycle- & Cycle-Aware Missing Row Imputation + Masking Validation"]
        C6["outputs/data_quality_report.json"]
    end

    subgraph W2["3. Workstream 2: Anomaly & Unconstrained Demand (src/anomalies.py)"]
        A1["Known Stockout Replacement (Requested_Units) & Backorder Carryover Deduction"]
        A2["Conservative Supply-Event Stockout Inference (Intermittent Zeros Preserved)"]
        A3["MAD-Z Outlier & Event Classification + Shortage Validation"]
        A4["Rolling Change-Point Ordering Cycles, Customer Switches & Dormant Accounts"]
        A5["outputs/train_enriched.csv & anomaly_register.csv"]
    end

    subgraph W3["4. Workstream 3: Drivers, Intermittency & Macro Stability (src/features.py)"]
        F1["Syntetos-Boylan Segmentation (ADI vs CV²)"]
        F2["Family × Macro Lead-Lag Cross-Correlation (0–6m)"]
        F3["Regime Stability Split-Half Test (2019–22 vs 2023–26) & EV Shift"]
        F4["Rolling-Origin Anchors & P2/P3/P4 Cycle Phases"]
    end

    subgraph W4["5. Workstream 4: Forecasting, Uncertainty & Reconciliation (src/forecasting.py)"]
        M1["In-Fold 2-Fold 19M Rolling Backtest (Chronological Inner Early Stopping + Refit)"]
        M2["Direct Multi-Origin Global LightGBM (0.70 L1 + 0.30 Tweedie)"]
        M3["Cold-Start Launches (Replaces_SKU Ramp), Orion Shutdown Transfer & Strict EOL=0"]
        M4["Calibrated Conformal + Quantile P10/P50/P90 & Empirical Coverage Check"]
        M5["Top-Down Ridge + Exact Integer Largest-Remainder Reconciliation"]
        M6["outputs/submission.csv, forecast_detailed.csv & run_manifest.json"]
    end

    subgraph W5["6. Workstream 5: Planning Control Tower (app.py + tests/)"]
        D1["Streamlit 12-View Interactive Control Tower (5 Required + 7 Optional)"]
        D2["Shared Global Filters Propagated Across All Relevant Views"]
        D3["Automated pytest Verification Suite (tests/test_pipeline.py)"]
    end

    RAW --> W1 --> W2 --> W3 --> W4 --> W5
```

---

## Repository Structure

```
.
├── app.py                              # 12-view Streamlit Control Tower (reads dynamically from outputs/)
├── run_pipeline.py                     # End-to-end execution pipeline with run_manifest.json reproducibility
├── requirements.txt                    # Python package requirements
├── pytest.ini                          # Pytest path & discovery config
├── .streamlit/config.toml              # Dashboard theme & headless configuration
├── Problem_Statement_Extended (4)07778b5.pdf
├── src/
│   ├── __init__.py
│   ├── config.py                       # Canonical schemas, regions, channels, customers, horizons
│   ├── utils.py                        # Date, SKU, region, channel, customer normalizers
│   ├── cleaning.py                     # Workstream 1: Cleaning, provenance, cycle-aware imputation & JSON report
│   ├── anomalies.py                    # Workstream 2: Stockout reconstruction, carryover, anomaly register & shifts
│   ├── features.py                     # Workstream 3: ADI/CV², macro lead-lag & stability, EV shift, events
│   └── forecasting.py                  # Workstream 4: In-fold backtesting, Direct LGBM, P10/P50/P90 & reconciliation
├── tests/
│   └── test_pipeline.py                # Unit, invariant, and output verification suite
├── student_data/                       # Raw input CSV files
└── outputs/                            # Generated datasets, reports, backtests, manifest & submission.csv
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
Optional flag if `outputs/run_manifest.json` confirms preprocessing code and input hashes are unchanged:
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

## Technical Summary by Workstream (Measured Outputs)

### Workstream 1 — Data Cleaning & Quality Gate (`src/cleaning.py`)
Every raw anomaly is logged in [outputs/data_quality_report.json](outputs/data_quality_report.json):

| File | Issue Category | Rows / Cells Fixed | Resolution Strategy |
|---|---|---:|---|
| `train.csv` | Non-standard `Date` formats (`YYYY/MM`, `MMM YYYY`, `MM-YYYY`) | 9,967 | Parsed to canonical `YYYY-MM` |
| `train.csv` | Transposed year `2062-MM` typos | 30 | Corrected to `2026-MM` |
| `train.csv` | `Year` / `Month` disagreement with `Date` | 246 | Recomputed strictly from authoritative `Date` |
| `train.csv` | Duplicate `Record_ID` loads | 3,682 | Deduplicated keeping latest `Load_Timestamp` |
| `train.csv` | Malformed `SKU_ID` (`bss_32`, `ELA062`, spaces) | 3,741 | Standardized to `[A-Z]{3}-NNN` |
| `train.csv` | Missing `Product_Family` / `SKU_Description` | 1,252 / 996 | Backfilled from `sku_master.csv` |
| `train.csv` | Inconsistent `Region` / `Sales_Channel` / `Customer_Name` | 5,992 / 3,745 / 2,490 | Mapped to 6 regions, 4 channels, 12 canonical customers |
| `train.csv` | Missing `Region` values | 942 | Deduced without test peeking; 8 ambiguous cases flagged with candidates (`0` nulls left) |
| `train.csv` | Negative `Units_Sold` (sign-flips) | 491 | All 491 confirmed against negative `Revenue_USD`; flipped to positive |
| `train.csv` | Price errors (`0.00`, `100x` cents, `10x`, `0.89x` EUR) | 295 / 614 / 385 / 498 | Restored exact per-`(SKU_ID, Year, Surcharge)` USD price |
| `train.csv` | `Units_Sold` recovered from `Revenue / Price` or `0` | 2,545 / 619 | Exact reconciliation using canonical USD price |
| `train.csv` | `10x`/`100x` unit & revenue scale errors + digit typos | 358 + 820 + 1,105 | Disambiguated against series median & canonical price |
| `train.csv` | ERP migration missing units + missing internal rows | 380 + 972 | Inserted explicit grid rows & lifecycle/cycle-aware imputed (masked validation WAPE `38.57%`) |
| `macro_indicators.csv` | 2019 `Auto_Production_YoY_Pct` scale, `2023-05` PMI `4.79`, dup `2022-06`, 5 NaNs | 12 + 1 + 1 + 5 | Rescaled `×100`, fixed PMI `×10`, averaged dup, interpolated (`0` nulls) |

Net result: `train.csv` cleaned from **248,248** raw rows to **245,538** unique `(Date, SKU_ID, Region)` rows with `0` nulls and exact `Units × Price = Revenue`.

---

### Workstream 2 — Anomaly Detection & Unconstrained Demand (`src/anomalies.py`)
- **Known Stockouts (`5,830` records, `95,997` confirmed unmet units)**: Replaced supply-constrained `Units_Sold` with `Requested_Units` from `inventory_stockouts.csv` (supply balance equation max error `= 0.0`).
- **Inferred Unlisted Stockouts (`4,733` records, `187,792` suspected unmet units)**: Restricted to supply-event windows (`EV-019` Semiconductor Allocation, `EV-039` Red Sea Export) and continuous-series drop-rebounds, preserving normal intermittent zeros (intermittent false-positive rate `0.20%` across `59,466` intermittent rows).
- **Backorder Carryover Deductions (`4,139` rows, `108,200` units deducted)**: Prevented double-counting catch-up shipments in months following known backorders or inferred shortages.
- **Estimation Share**: **`2.90%`** of total unconstrained demand comes from estimation/reconstruction (with full row-level provenance stored in `train_enriched.csv`).
- **Anomaly Register (`37,945` flagged events)** in [outputs/anomaly_register.csv](outputs/anomaly_register.csv).
- **Behavioral Shifts (`160` detected)** in [outputs/behavioral_shifts.csv](outputs/behavioral_shifts.csv): **107** rolling change-point ordering-cycle changes, **37** customer switches, and **16** dormant accounts.

---

### Workstream 3 — Drivers, Intermittency & Macro Stability (`src/features.py`)
- **Syntetos-Boylan Intermittency (`3,083` series)**: **2,205 Smooth**, **743 Intermittent**, **94 Erratic**, **41 Lumpy**.
- **Macro Lead-Lag & Stability (`392` family-indicator-lag pairs)**: Split-half stability (`2019–2022` vs `2023–2026`): **13 Stable**, **17 Lag-Shifted**, **26 Sign-Flip / Regime Shift**.
- **EV Structural Transition** ([outputs/ev_shift_analysis.json](outputs/ev_shift_analysis.json)): EV SKU demand correlates positively with `EV_Adoption_Index`, while ICE-only SKU demand correlates negatively.

---

### Workstream 4 — Forecasting Architecture, Backtesting & Reconciliation (`src/forecasting.py`)

#### Modeling & Validation Design
1. **In-Fold Preprocessing & Chronological Validation**: All demand reconstruction, intermittency classification, replacement curves, dormant-account detection, and top-down Ridge targets are computed strictly inside each backtest fold (`<= cutoff`). LightGBM early stopping uses a chronological inner validation block without overlapping target months, then refits on the full eligible training set.
2. **Ensemble**: `0.45 × LightGBM (regression_l1) + 0.30 × LightGBM (tweedie, p=1.40) + 0.25 × LightGBM (poisson)` with chronological inner-validation per-`Product_Family` bias calibration, benchmarked against **Seasonal Naive**, **Moving Average (6M)**, **SBA Intermittent**, **Hybrid (LGBM + SBA)**, and the **Final Pipeline (Reconciled)**.
3. **Cold-Start Launches, Orion Shutdown & EOL**: Empirical replacement ramp curve learned from 6 historical pairs (`0.190 → 0.570 → 0.951 → 1.007 → 1.007 → 1.409` across months `0..5+`, leave-one-pair-out backtest WAPE `97.06%`, Bias `+20.53%`) using 12m predecessor baselines excluding EOL ramp-down, transferred to `PMP-020`, `PTC-029`, and `THM-012` with overlap conservation. Future-only `EV-062` Orion Driveline North America shutdown (`2027-07..2027-08`) applies a `0.294` multiplier transferred from `EV-038` (Nexon strike). Strict `0` enforced after `EOL_Date` and before `Launch_Date`.
4. **Uncertainty & Reconciliation**: Nominal 80% `P10–P90` intervals achieved **`82.11%`** empirical out-of-sample coverage on held-out backtest data (mean width `41.59` units; pinball losses: P10 `2.6826`, P50 `6.9533`, P90 `3.8754`). Per-`Product_Family` non-linear top-down reconciliation reduced global monthly WAPE from `8.61%` to `7.28%` with `hierarchy_reconciliation_max_diff = 0`.

#### 2-Fold 19-Month Rolling-Origin Backtest Results (`2023-09` & `2025-03` Cutoffs)

| Model | Avg WAPE (%) | Avg Bias (%) | Fold 1 WAPE / Bias | Fold 2 WAPE / Bias |
|---|---:|---:|---:|---:|
| **Final Pipeline (Reconciled)** | **29.11%** | **-1.98%** | `28.89% / -8.45%` | `29.33% / +4.49%` |
| Global LightGBM (Raw) | 29.48% | -1.01% | `29.03% / -9.30%` | `29.92% / +7.27%` |
| Hybrid (LGBM + SBA) | 31.12% | -1.39% | `30.91% / -9.51%` | `31.33% / +6.73%` |
| Seasonal Naive (`t - 12`) | 37.80% | -1.46% | `38.31% / -7.30%` | `37.30% / +4.37%` |
| SBA Intermittent | 47.98% | -10.34% | `48.48% / -14.70%` | `47.49% / -5.99%` |
| Moving Average (6M) | 49.49% | +0.19% | `49.08% / -5.02%` | `49.89% / +5.39%` |

#### Backtest Accuracy by Target Provenance (`Final Pipeline`)
- **Observed**: `29.24%` WAPE (`-1.62%` Bias)
- **Known_Stockout (`Requested_Units`)**: `29.96%` WAPE (`-1.87%` Bias)
- **Reconstructed (Inferred Shortages / Imputed)**: `25.61%` WAPE (`-10.98%` Bias)

#### Submission Summary ([outputs/submission.csv](outputs/submission.csv))
- **Rows**: `58,219` (exact `test.csv` key alignment, `0` nulls, non-negative integers)
- **19-Month Total Forecast (P50)**: **2,838,075 units** | **\$2,550.35M**
- **Calibrated Aggregate P10–P90 Range**: **2,834,975 – 2,984,106 units**
- **SKU-Level Procurement Buffer Sum (Row P10–P90 Sum)**: **1,664,515 – 4,160,870 units**
- **Hierarchy Reconciliation Max Error**: **`0`**

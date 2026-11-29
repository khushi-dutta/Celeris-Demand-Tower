<!-- HEADER -->
<div align="center">

<img src="https://capsule-render.vercel.app/api?type=rect&height=260&color=0:0F172A,50:0369A1,100:10B981&text=Celeris%20Demand%20Tower&fontSize=72&fontColor=ffffff&animation=fadeIn&fontAlignY=52&desc=Unconstrained%20Demand%20Reconstruction%20%26%2019-Month%20S%26OP%20Forecasting&descAlignY=74&descSize=17" width="100%"/>

<br/>

![Python](https://img.shields.io/badge/Python-3.13-3776AB?style=for-the-badge&logo=python&logoColor=white)
![LightGBM](https://img.shields.io/badge/Model-LightGBM_Ensemble-02569B?style=for-the-badge)
![Streamlit](https://img.shields.io/badge/Control_Tower-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Plotly](https://img.shields.io/badge/Visuals-Plotly-3F4F75?style=for-the-badge&logo=plotly&logoColor=white)
![Pytest](https://img.shields.io/badge/Tests-Pytest_Verified-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white)
![Leakage](https://img.shields.io/badge/Validation-Zero_Leakage-10B981?style=for-the-badge)

<br/>

---

### *"ERP shipment logs say demand collapsed 40%. In reality, the warehouse ran out of stock."*
### *"Celeris Demand Tower separates true customer demand from supply failures across 248,248 corrupted ERP records."*
### *"And unlike standard forecasts: every number reconciles to zero error and ships with calibrated P10/P50/P90 procurement buffers."*

---

<table>
<tr>
<td align="center" width="170">
<h2><b>29.11%</b></h2>
<sub>19M Backtest WAPE<br/>vs 37.80% Seasonal Naive</sub>
</td>
<td align="center" width="170">
<h2><b>283,789</b></h2>
<sub>Unmet Units Recovered<br/>5,830 known + 4,733 unlisted</sub>
</td>
<td align="center" width="170">
<h2><b>82.11%</b></h2>
<sub>Empirical P10–P90<br/>calibrated 80% coverage</sub>
</td>
<td align="center" width="170">
<h2><b>0.0</b></h2>
<sub>Hierarchy Recon Diff<br/>exact integer reconciliation</sub>
</td>
<td align="center" width="170">
<h2><b>58,219</b></h2>
<sub>Forecast Rows<br/>Nov 2026 – May 2028, 0 nulls</sub>
</td>
</tr>
</table>

</div>

---

## Table of Contents

[The Problem](#the-problem) · [The Solution](#the-solution) · [System Architecture](#system-architecture) · [Data Pipeline & Results](#data-pipeline--results) · [Control Tower Dashboard](#control-tower-dashboard) · [Tech Stack](#tech-stack) · [Quick Start](#quick-start) · [Project Structure](#project-structure)

---

## The Problem

> Industrial S&OP teams cannot plan 19 months ahead when **ERP shipment history is both corrupted and supply-censored.** Training a model on raw shipments teaches it to forecast stockouts instead of demand.

Across **Celeris Automobili Industrial** (601 SKUs, 7 product families, 6 regions, 4 channels, 12 OEM/tier-1 accounts), raw operational exports fail on four fronts:

```text
01. Corrupted Ledger       -> 9,967 bad dates, 3,682 duplicate IDs, 10x/100x price & unit shifts, 942 null regions
02. Censored Demand        -> 5,830 recorded stockouts + 4,733 unlisted shortages depressed historical shipments
03. Structural Regimes     -> EV adoption is accelerating ICE decline while macro indicators shift lead-lags (0-6M)
04. Uncalibrated Horizons  -> Single point forecasts hide tail risk across 19-month procurement and capacity plans
```

**The core insight:** Shipments are not demand. Before a single model can be trained, the pipeline must audit the ERP ledger, recover lost and backordered demand without double-counting carryover, and validate every transformation strictly inside rolling-origin folds.

---

## The Solution

**Celeris Demand Tower** is a reproducible, zero-leakage forecasting and S&OP planning pipeline (`run_pipeline.py`) paired with a 12-view interactive Control Tower (`app.py`):

1. **Audits & Reconciles** raw ERP history (`248,248` -> `245,538` unique `(Date, SKU_ID, Region)` rows, `0` remaining nulls, exact `Units x Price = Revenue`)
2. **Reconstructs** unconstrained demand from `5,830` known stockouts (`95,997` units), `4,733` event-window unlisted shortages (`187,792` units), and `4,139` backorder carryover deductions (`108,200` units)
3. **Profiles** demand intermittency (`3,083` series via Syntetos-Boylan `ADI / CV2`), macro lead-lag stability (`392` family-indicator-lag pairs), and EV vs. ICE structural shifts
4. **Forecasts** 19 months ahead (`2026-11` to `2028-05`) using a multi-origin **Global LightGBM Ensemble** (`0.45 L1 + 0.30 Tweedie + 0.25 Poisson`) with in-fold `Replaces_SKU` cold-start ramps and event transfer (`EV-062` Orion shutdown)
5. **Calibrates & Reconciles** conformal + quantile `P10 / P50 / P90` intervals (`82.11%` empirical coverage) and enforces exact integer top-down hierarchy reconciliation (`max diff = 0`)
6. **Visualizes** every proof point in a 12-view dark-slate Streamlit Control Tower, including side-by-side **Shipments vs. Reconstructed Demand** diagnostics (`ELA-008` in Europe, `THM-068` in Asia Pacific)

```text
Corrupted ERP + Stockouts -> Quality Gate -> Unconstrained Demand -> Macro/Cycle Features -> LGBM Ensemble + Conformal P10/P90 -> Reconciled 19M S&OP Plan
```

---

## System Architecture

```mermaid
flowchart TD
    classDef input fill:#1e293b,stroke:#64748b,stroke-width:1.5px,color:#f8fafc
    classDef core fill:#0f172a,stroke:#38bdf8,stroke-width:1.5px,color:#f8fafc
    classDef out fill:#064e3b,stroke:#10b981,stroke-width:1.5px,color:#ecfdf5

    subgraph DATA["Raw Inputs (student_data/)"]
        T["train.csv (248,248) & test.csv (58,219)"]:::input
        S["inventory_stockouts.csv (5,830) & sku_master.csv (601)"]:::input
        M["macro_indicators.csv (114) & events_calendar.csv (68)"]:::input
    end

    T --> W1
    S --> W2
    M --> W3

    subgraph PIPELINE["End-to-End Pipeline (run_pipeline.py)"]
        W1["1. Quality Gate (src/cleaning.py)\nDedup · USD Price · 10x/100x Fixes · Cycle Imputation"]:::core
        W2["2. Demand Reconstruction (src/anomalies.py)\nKnown Stockouts · Unlisted Inference · Carryover Deduction"]:::core
        W3["3. Feature & Regime Engine (src/features.py)\nADI/CV2 · Macro Lead-Lag (0-6M) · EV Shift"]:::core
        W4["4. Forecasting & Reconciliation (src/forecasting.py)\n2-Fold 19M Backtest · LGBM Ensemble · Conformal P10/P90 · Ridge"]:::core

        W1 --> W2 --> W3 --> W4
    end

    W4 --> OUT1["outputs/submission.csv\n58,219 rows · 2.84M P50 units · $2.55B"]:::out
    W4 --> OUT2["outputs/backtest & manifest\n29.11% WAPE · 82.11% P10-P90 · 0 Recon Diff"]:::out
    OUT1 --> UI["5. Planning Control Tower (app.py)\n12 Views · 5 Global Filters · What-If Simulator"]:::core
    OUT2 --> UI
    UI --> QA["Verification (tests/test_pipeline.py)\nAutomated pytest Suite"]:::out
```

---

## Data Pipeline & Results

### 2-Fold 19-Month Rolling-Origin Backtest (`2023-09` & `2025-03` Cutoffs)

All demand reconstruction, intermittency classification, replacement curves, and top-down Ridge targets are computed strictly inside each fold (`<= cutoff`) with zero future leakage:

| Model | Avg WAPE (%) | Avg Bias (%) | Fold 1 WAPE / Bias | Fold 2 WAPE / Bias |
|---|---:|---:|---:|---:|
| **Final Pipeline (Reconciled)** | **29.11%** | **-1.98%** | `28.89% / -8.45%` | `29.33% / +4.49%` |
| Global LightGBM (Raw) | 29.48% | -1.01% | `29.03% / -9.30%` | `29.92% / +7.27%` |
| Hybrid (LGBM + SBA) | 31.12% | -1.39% | `30.91% / -9.51%` | `31.33% / +6.73%` |
| Seasonal Naive (`t - 12`) | 37.80% | -1.46% | `38.31% / -7.30%` | `37.30% / +4.37%` |
| SBA Intermittent | 47.98% | -10.34% | `48.48% / -14.70%` | `47.49% / -5.99%` |
| Moving Average (6M) | 49.49% | +0.19% | `49.08% / -5.02%` | `49.89% / +5.39%` |

**Accuracy by Target Provenance (`Final Pipeline`):**
- **Observed**: `29.24%` WAPE (`-1.62%` Bias)
- **Known_Stockout (`Requested_Units`)**: `29.96%` WAPE (`-1.87%` Bias)
- **Reconstructed (Inferred Shortages / Imputed)**: `25.61%` WAPE (`-10.98%` Bias)

### Workstream 1: Data Cleaning & Quality Gate (`src/cleaning.py`)

Logged in [outputs/data_quality_report.json](outputs/data_quality_report.json):

| File | Issue Category | Rows / Cells Fixed | Resolution Strategy |
|---|---|---:|---|
| `train.csv` | Non-standard `Date` formats (`YYYY/MM`, `MMM YYYY`, `MM-YYYY`) | 9,967 | Parsed to canonical `YYYY-MM` |
| `train.csv` | Transposed year `2062-MM` typos | 30 | Corrected to `2026-MM` |
| `train.csv` | `Year` / `Month` disagreement with `Date` | 246 | Recomputed from authoritative `Date` |
| `train.csv` | Duplicate `Record_ID` loads | 3,682 | Deduplicated keeping latest `Load_Timestamp` |
| `train.csv` | Malformed `SKU_ID` (`bss_32`, `ELA062`, spaces) | 3,741 | Standardized to `[A-Z]{3}-NNN` |
| `train.csv` | Missing `Product_Family` / `SKU_Description` | 1,252 / 996 | Backfilled from `sku_master.csv` |
| `train.csv` | Inconsistent `Region` / `Sales_Channel` / `Customer_Name` | 5,992 / 3,745 / 2,490 | Mapped to 6 regions, 4 channels, 12 canonical customers |
| `train.csv` | Missing `Region` values | 942 | Deduced without test peeking (`0` nulls left) |
| `train.csv` | Negative `Units_Sold` (sign-flips) | 491 | Validated against negative `Revenue_USD` and flipped |
| `train.csv` | Price errors (`0.00`, `100x` cents, `10x`, `0.89x` EUR) | 295 / 614 / 385 / 498 | Restored exact per-`(SKU_ID, Year, Surcharge)` USD price |
| `train.csv` | `Units_Sold` recovered from `Revenue / Price` or `0` | 2,545 / 619 | Exact reconciliation using canonical USD price |
| `train.csv` | `10x`/`100x` scale errors + digit typos | 358 + 820 + 1,105 | Disambiguated against series median & canonical price |
| `train.csv` | ERP migration missing units + missing internal rows | 380 + 972 | Inserted grid rows & cycle-aware imputed (WAPE `38.57%`) |
| `macro_indicators.csv` | 2019 `Auto_Production_YoY_Pct` scale, `2023-05` PMI, dup, NaNs | 12 + 1 + 1 + 5 | Rescaled `x100`, fixed PMI `x10`, averaged dup, interpolated |

### Workstream 2: Unconstrained Demand Reconstruction (`src/anomalies.py`)

- **Known Stockouts (`5,830` records, `95,997` confirmed unmet units)**: Replaced supply-constrained `Units_Sold` with `Requested_Units` from `inventory_stockouts.csv` (supply balance max error `= 0.0`).
- **Inferred Unlisted Stockouts (`4,733` records, `187,792` suspected unmet units)**: Restricted to supply-event windows (`EV-019` Semiconductor Allocation, `EV-039` Red Sea Export) and continuous-series drop-rebounds, preserving normal intermittent zeros (`0.20%` false-positive rate across `59,466` intermittent rows).
- **Backorder Carryover Deductions (`4,139` rows, `108,200` units deducted)**: Prevented double-counting catch-up shipments in months following known backorders or inferred shortages.
- **Estimation Share & Registers**: `2.90%` of total unconstrained demand is reconstructed, with `37,945` anomaly events ([outputs/anomaly_register.csv](outputs/anomaly_register.csv)) and `160` behavioral shifts ([outputs/behavioral_shifts.csv](outputs/behavioral_shifts.csv)).

### Workstream 3 & 4: Drivers, Cold-Start Lifecycle & Submission (`src/features.py`, `src/forecasting.py`)

- **Intermittency (`3,083` series)**: `2,205` Smooth, `743` Intermittent, `94` Erratic, `41` Lumpy.
- **Macro Stability (`392` pairs)**: `13` Stable, `17` Lag-Shifted, `26` Regime/Sign-Flip; EV demand correlates positively with `EV_Adoption_Index` while ICE declines.
- **Cold-Start & Events**: Replacement ramp (`0.190 -> 0.570 -> 0.951 -> 1.007 -> 1.007 -> 1.409` across months `0..5+`) learned from 6 historical pairs and transferred to `PMP-020`, `PTC-029`, and `THM-012`; `EV-062` Orion Driveline North America shutdown (`2027-07..2027-08`) applies a `0.294` multiplier transferred from `EV-038`; strict `0` enforced after `EOL_Date` and before `Launch_Date`.
- **Submission ([outputs/submission.csv](outputs/submission.csv))**: `58,219` rows, `0` nulls, `2,838,075` P50 units (`$2,550.35M`), calibrated aggregate `P10–P90` range `2,834,975 – 2,984,106` units, SKU-level procurement buffer sum `1,664,515 – 4,160,870` units, hierarchy reconciliation max diff `= 0`.

---

## Control Tower Dashboard

[app.py](app.py) loads precomputed `outputs/` via `@st.cache_resource` with column-pruned CSV reads and propagates 5 shared global filters (**Product Family**, **SKU ID**, **Region**, **Sales Channel**, **Customer**) across 12 interactive views:

1. **Executive Overview**: History-to-Forecast continuous timeline (Units / Revenue toggle with P10–P90 band), Family x Region heatmap, Quarterly S&OP bands, Top 10 SKUs, Top 8 customers, and powertrain mix.
2. **Data Health & Audit**: Before-vs-after cleaning scorecard and 15-category issue breakdown.
3. **Demand Explorer**: Seasonality index heatmap, Syntetos-Boylan intermittency scatter (`ADI` vs `CV2`), and SKU-Region drilldown.
4. **Anomaly Monitor**: Flagged anomaly timeline, category breakdown, and tabbed Anomaly Register + Behavioral Shifts.
5. **Forecast & Accuracy**: 6-model backtest table, horizon `1–19` WAPE decay, hierarchy accuracy ladder, provenance breakdown, and Top 15 LightGBM drivers.
6. **Macro Lead/Lag & EV Shift**: Optimal lead-time matrix (`0–6M`), split-half stability (`2019–22` vs `2023–26`), and EV vs. ICE transition.
7. **What-If Scenario Simulator**: Live macro/pricing elasticity sliders with 4 one-click scenario presets.
8. **Procurement Plan P90**: Base P50 vs. SKU-level P90 safety buffer schedule.
9. **Lifecycle & Launches**: EOL-to-New-Launch transitions (`PMP-003 -> PMP-020`, `PTC-005 -> PTC-029`, `THM-001 -> THM-012`).
10. **Stockouts & Lost Sales**: **Shipments vs. Reconstructed Demand** spotlight charts (`ELA-008` in Europe and `THM-068` in Asia Pacific) with shaded unmet-demand gaps, stockout/backorder markers, and an interactive SKU-Region inspector, plus root-cause and regional breakdowns.
11. **Planner Exception List**: Behavioral shifts, highest-uncertainty SKU-regions, and upcoming forecast-window events.
12. **Data & Report Download**: Submission-readiness scorecard and one-click CSV/JSON export grid.

---

## Tech Stack

| Layer | Technology | Role |
|---|---|---|
| **Core Runtime** | ![Python](https://img.shields.io/badge/Python_3.13-3776AB?style=flat-square&logo=python&logoColor=white) | End-to-end deterministic pipeline orchestration |
| **Forecasting** | ![LightGBM](https://img.shields.io/badge/LightGBM-02569B?style=flat-square) | Multi-origin `L1 + Tweedie + Poisson` & quantile models |
| **Data & Numerics** | ![Pandas](https://img.shields.io/badge/Pandas_&_NumPy-150458?style=flat-square&logo=pandas&logoColor=white) ![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white) | Ledger reconciliation, Ridge reconciliation, conformal calibration |
| **Control Tower** | ![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white) ![Plotly](https://img.shields.io/badge/Plotly-3F4F75?style=flat-square&logo=plotly&logoColor=white) | 12-view dark-slate executive planning dashboard |
| **Verification** | ![Pytest](https://img.shields.io/badge/Pytest-0A9EDC?style=flat-square&logo=pytest&logoColor=white) | Schema, invariant, and output integrity test suite |

---

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the Full Pipeline

```bash
python run_pipeline.py
```

Skip preprocessing when `outputs/run_manifest.json` confirms input and code hashes are unchanged:

```bash
python run_pipeline.py --skip-cleaning
```

### 3. Run Verification Tests

```bash
pytest -v
```

### 4. Launch the Control Tower

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## Project Structure

```text
MKS-AI-ML-Hackathon/
├── app.py                              # 12-view Streamlit Control Tower
├── run_pipeline.py                     # End-to-end pipeline with run_manifest.json lineage
├── requirements.txt                    # Python dependencies
├── pytest.ini                          # Pytest configuration
├── .streamlit/config.toml              # Dark-slate dashboard theme
├── src/
│   ├── config.py                       # Canonical schemas, regions, channels, horizons
│   ├── utils.py                        # Date, SKU, region, channel, customer normalizers
│   ├── cleaning.py                     # Workstream 1: Quality gate & cycle-aware imputation
│   ├── anomalies.py                    # Workstream 2: Stockout reconstruction & carryover
│   ├── features.py                     # Workstream 3: ADI/CV2, macro lead-lag & EV shift
│   └── forecasting.py                  # Workstream 4: Backtesting, LGBM ensemble & reconciliation
├── tests/
│   └── test_pipeline.py                # Unit, invariant, and output verification suite
├── student_data/                       # Raw ERP & external CSV inputs
└── outputs/                            # Cleaned data, backtests, manifest & submission.csv
```

---

## The Key Innovation

Most demand forecasting pipelines take ERP shipments at face value and optimize RMSE on a noisy table.

**Celeris Demand Tower** proves that **data reconstruction is the highest-leverage modeling step**: by separating genuine demand from known stockouts, event-window shortages, and backorder carryover strictly inside rolling-origin folds, the ensemble cuts 19-month WAPE from **37.80%** to **29.11%** while guaranteeing **zero hierarchy reconciliation error** across all 58,219 forecast rows.

---

<div align="center">

### Celeris Automobili Industrial · Demand Forecasting & S&OP Control Tower

*"Corrupted ERP History In. Reconciled, Calibrated 19-Month Demand Plan Out."*

[![Footer](https://capsule-render.vercel.app/api?type=rect&color=0:0F172A,50:0369A1,100:10B981&height=110&section=footer&animation=fadeIn)](https://github.com/khushi-dutta/MKS-AI-ML-Hackathon)

</div>

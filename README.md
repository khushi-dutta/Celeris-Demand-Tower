<!-- HEADER -->
<div align="center">

<img src="https://capsule-render.vercel.app/api?type=rect&height=240&color=0:0B0F14,55:1E293B,100:065F46&text=Celeris%20Demand%20Tower&fontSize=70&fontColor=ffffff&animation=fadeIn&fontAlignY=50&desc=Unconstrained%20Demand%20Reconstruction%20%C2%B7%2019-Month%20Demand%20Forecasting&descAlignY=74&descSize=17" width="100%"/>

<br/>

[![Live Control Tower](https://img.shields.io/badge/Live_Control_Tower-Launch_App-10B981?style=for-the-badge&logo=streamlit&logoColor=white)](https://celeris-demand-tower-me6kkvdqz9gbhjpb2kklfk.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3.13-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Ensemble](https://img.shields.io/badge/Model-LGBM_%C2%B7_CatBoost_%C2%B7_XGBoost-02569B?style=for-the-badge)
![Streamlit](https://img.shields.io/badge/Control_Tower-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Plotly](https://img.shields.io/badge/Visuals-Plotly-3F4F75?style=for-the-badge&logo=plotly&logoColor=white)
![Pytest](https://img.shields.io/badge/Tests-Pytest_Verified-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white)
![Leakage](https://img.shields.io/badge/Validation-Zero_Leakage-10B981?style=for-the-badge)

<br/>

### *"ERP shipment logs say demand collapsed 40%. In reality, the warehouse ran out of stock."*

<table>
<tr>
<td align="center" width="200">
<h2><b>29.70%</b></h2>
<sub>19M Backtest WAPE<br/>-0.89% Bias (vs 37.80% Naive)</sub>
</td>
<td align="center" width="200">
<h2><b>283,789</b></h2>
<sub>Unmet Units Recovered<br/>5,830 known + 4,733 unlisted</sub>
</td>
<td align="center" width="200">
<h2><b>81.38%</b></h2>
<sub>Empirical P10–P90<br/>ρ=0.099 portfolio calibration</sub>
</td>
<td align="center" width="200">
<h2><b>58,219</b></h2>
<sub>Forecast Rows<br/>Nov 2026 – May 2028, 0 nulls</sub>
</td>
</tr>
</table>

**[Open Live Control Tower](https://celeris-demand-tower-me6kkvdqz9gbhjpb2kklfk.streamlit.app/)** (Deployed Streamlit App, or run locally via `streamlit run app.py`)

<br/>

![Celeris Control Tower Dashboard Preview](assets/dashboard_preview.gif)

</div>

---

## The Problem & Core Insight

Industrial S&OP teams cannot plan 19 months ahead when **ERP shipment history is both corrupted and supply-censored.** Training a model on raw shipments teaches it to forecast stockouts instead of true customer demand.

Across **Celeris Automobili Industrial** (601 SKUs, 7 product families, 6 regions, 4 channels, 12 OEM/tier-1 accounts), **Celeris Demand Tower** solves four failure modes before a single tree is trained:

- **Corrupted ERP Ledger**: Repairs malformed dates, duplicate loads, missing regions, sign-flips, and `10x`/`100x` price and unit shifts with full row-level provenance.
- **Supply-Censored Shipments**: Separates true demand from recorded stockouts and event-window shortages while deducting backorder carryover so catch-up shipments are never double-counted.
- **Regime & Lifecycle Shifts**: Models EV-vs-ICE structural divergence, shifting macro lead-lags (`0–6M`), historical replacement ramps (`Replaces_SKU`), and strict `EOL` cutoffs.
- **Risk-Aware S&OP Execution**: Pairs multi-origin point forecasts with calibrated `P10/P50/P90` procurement buffers and exact integer top-down hierarchy reconciliation.

> **Core Innovation:** Data reconstruction is the highest-leverage modeling step. Separating genuine demand from supply failures strictly inside rolling-origin folds and pairing it with a WAPE-optimal multi-model ensemble cuts 19-month forecast error by **8.10 percentage points** over Seasonal Naive (with **-0.89%** overall bias) while guaranteeing zero hierarchy reconciliation error.

---

## Backtest Proof (2-Fold 19-Month Rolling-Origin)

Evaluated across two 19-month out-of-sample cutoffs (`2023-09` and `2025-03`) with all reconstruction, intermittency, replacement curves, and Ridge targets fit strictly `<= cutoff`:

| Model | Avg WAPE (%) | Avg Bias (%) | Fold 1 WAPE / Bias | Fold 2 WAPE / Bias |
|---|---:|---:|---:|---:|
| **Final Pipeline (Reconciled)** | **29.70%** | **-0.89%** | `28.76% / -9.89%` | `30.64% / +8.11%` |
| Global LightGBM (Raw) | 30.49% | +0.43% | `29.07% / -11.23%` | `31.91% / +12.09%` |
| Hybrid (LGBM + SBA) | 32.01% | -0.03% | `31.02% / -11.38%` | `33.00% / +11.33%` |
| Seasonal Naive (`t - 12`) | 37.80% | -1.46% | `38.31% / -7.30%` | `37.30% / +4.37%` |
| SBA Intermittent | 47.98% | -10.34% | `48.48% / -14.70%` | `47.49% / -5.99%` |
| Moving Average (6M) | 49.49% | +0.19% | `49.08% / -5.02%` | `49.89% / +5.39%` |

**Accuracy by Target Provenance (`Final Pipeline`):** Observed `29.81%` WAPE (`-0.48%` Bias) · Known Stockout `30.70%` WAPE (`-0.57%` Bias) · Reconstructed `26.78%` WAPE (`-11.28%` Bias).

---

## System Architecture

```mermaid
flowchart LR
    classDef input fill:#1e293b,stroke:#64748b,stroke-width:1.5px,color:#f8fafc
    classDef core fill:#0f172a,stroke:#38bdf8,stroke-width:1.5px,color:#f8fafc
    classDef out fill:#064e3b,stroke:#10b981,stroke-width:1.5px,color:#ecfdf5

    subgraph DATA["1. Raw Inputs (student_data/)"]
        direction TB
        T["train.csv (248,248)\ntest.csv (58,219)"]:::input
        S["stockouts (5,830)\nsku_master (601)"]:::input
        M["macro (114)\nevents (68)"]:::input
    end

    subgraph PREP["2. Cleaning + Demand Reconstruction"]
        direction TB
        W1["Quality Gate (cleaning.py)\nDedup · USD Price · 10x Fixes · Impute"]:::core
        W2A["Known Stockouts (anomalies.py)\nRequested_Units · Carryover -108.2k"]:::core
        W2B["Unlisted Inference (anomalies.py)\nEvent-Window Shortages · Zeros Kept"]:::core
        W1 --> W2A --> W2B
    end

    subgraph MODEL["3. Features + Multi-Origin Modeling"]
        direction TB
        W3["Drivers (features.py)\nADI/CV2 · Macro Lags (0-6M) · EV Shift"]:::core
        W4A["Diverse Ensemble (forecasting.py)\nLGBM (L1/Tw/Poi) + Hurdle + CatBoost + XGB"]:::core
        W4B["Lifecycle + Events\nReplaces_SKU Ramp · Orion 0.294 · EOL=0"]:::core
        W3 --> W4A --> W4B
    end

    subgraph SERVE["4. Calibration, Outputs + Control Tower"]
        direction TB
        W4C["Uncertainty + Recon\nConformal P10/P90 (81.38%) · ρ=0.099 · Ridge"]:::core
        OUT["outputs/submission.csv · backtest\n58,219 rows · 29.70% WAPE · 0 Diff"]:::out
        UI["Control Tower (app.py) + pytest\n12 Views · TreeSHAP · 28 AppTest/Unit"]:::core
        W4C --> OUT --> UI
    end

    T --> W1
    S --> W2A
    M --> W3
    W2B --> W3
    W4B --> W4C
```

---

## How It Works (Deep Dives)

<details>
<summary><strong>Workstream 1: Data Cleaning & Quality Gate (src/cleaning.py) | 14-Category Audit</strong></summary>

Logged in [outputs/data_quality_report.json](outputs/data_quality_report.json). Net result: `248,248` raw rows cleaned to `245,538` unique `(Date, SKU_ID, Region)` rows with `0` nulls and exact `Units x Price = Revenue`.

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

</details>

<details>
<summary><strong>Workstreams 2–4: Demand Reconstruction, Macro Drivers, Lifecycle & Submission</strong></summary>

- **Known Stockouts (`src/anomalies.py`)**: Replaced `5,830` supply-constrained records (`95,997` unmet units) with `Requested_Units` from `inventory_stockouts.csv` (supply balance max error `= 0.0`).
- **Inferred Unlisted Stockouts**: Detected `4,733` event-window shortages (`187,792` suspected unmet units) restricted to `EV-019` (Semiconductor Allocation) and `EV-039` (Red Sea Export) plus continuous drop-rebounds, preserving normal intermittent zeros (`0.20%` false-positive rate across `59,466` intermittent rows).
- **Backorder Carryover Deduction**: Deducted `108,200` carryover units across `4,139` post-shortage rows to prevent double-counting catch-up shipments (`2.90%` total estimation share; `37,945` anomaly events and `160` behavioral shifts logged).
- **Intermittency & Macro Stability (`src/features.py`)**: Profiled `3,083` series (`2,205` Smooth, `743` Intermittent, `94` Erratic, `41` Lumpy) and `392` family-indicator-lag pairs (`13` Stable, `17` Lag-Shifted, `26` Regime/Sign-Flip), capturing EV growth vs. ICE decline.
- **Diverse Multi-Origin Ensemble & Bias Calibration (`src/forecasting.py`)**: Trains 6 diverse models per fold (`LightGBM L1`, `LightGBM Tweedie`, `LightGBM Poisson`, 2-stage `LightGBM Hurdle` classifier + regressor, `CatBoost`, and `XGBoost`), learns regime-specific convex blend weights (`Smooth/Erratic` vs. `Intermittent/Lumpy`) via SLSQP directly minimizing WAPE on the chronological inner validation split, and applies shrunk `Horizon_Bucket × Product_Family` (`H1–6`, `H7–12`, `H13–19`) bias calibration.
- **Cold-Start, Events & Reconciliation (`src/forecasting.py`)**: Learned empirical replacement ramp (`0.185 -> 0.544 -> 0.925 -> 1.010 -> 1.010 -> 1.050`) across 6 historical pairs and transferred to `PMP-020`, `PTC-029`, `THM-012`; applied `0.294` multiplier from `EV-038` to `EV-062` Orion Driveline North America shutdown (`2027-07..2027-08`); enforced strict `0` outside `[Launch_Date, EOL_Date]`.
- **Explainability & Submission ([outputs/submission.csv](outputs/submission.csv))**: `2,823,242` P50 units (`$2,528.76M`), calibrated aggregate `P10–P90` range `2,785,010 – 2,962,150` units, SKU-level procurement buffer sum `1,656,023 – 4,133,303` units, portfolio correlation `ρ = 0.0986`, per-SKU TreeSHAP driver attributions in [outputs/forecast_drivers.csv](outputs/forecast_drivers.csv), and hierarchy reconciliation max diff `= 0`.

</details>

<details>
<summary><strong>Control Tower Dashboard (app.py) | 12 Interactive Views</strong></summary>

Reads precomputed `outputs/` via `@st.cache_resource` with column-pruned CSV loading and 5 shared global filters (**Product Family**, **SKU ID**, **Region**, **Sales Channel**, **Customer**):

1. **Executive Overview**: History-to-Forecast timeline (Units / Revenue toggle with `P10–P90` band), Family x Region heatmap, Quarterly S&OP bands, Top 10 SKUs, Top 8 customers, and powertrain mix.
2. **Data Health & Audit**: Before-vs-after cleaning scorecard and 15-category issue breakdown.
3. **Demand Explorer**: Seasonality index heatmap, Syntetos-Boylan intermittency scatter (`ADI` vs `CV2`), and SKU-Region drilldown.
4. **Anomaly Monitor**: Flagged anomaly timeline, category breakdown, and Anomaly Register + Behavioral Shifts.
5. **Forecast & Accuracy**: 6-model backtest table, horizon `1–19` WAPE decay, hierarchy accuracy ladder, provenance breakdown, Top 15 LightGBM drivers, and **Per-SKU TreeSHAP Driver Waterfall (`pred_contrib`)** with correlated `ρ=0.099` P10–P90 bands.
6. **Macro Lead/Lag & EV Shift**: Optimal lead-time matrix (`0–6M`), split-half stability (`2019–22` vs `2023–26`), and EV vs. ICE transition.
7. **What-If Scenario Simulator**: Live macro/pricing elasticity sliders with 4 one-click scenario presets.
8. **Procurement Plan P90**: Base P50 vs. SKU-level P90 safety buffer schedule.
9. **Lifecycle & Launches**: EOL-to-New-Launch transitions (`PMP-003 -> PMP-020`, `PTC-005 -> PTC-029`, `THM-001 -> THM-012`).
10. **Stockouts & Lost Sales**: **Shipments vs. Reconstructed Demand** spotlight charts (`ELA-008` in Europe and `THM-068` in Asia Pacific) with shaded unmet-demand gaps, stockout/backorder markers, interactive SKU-Region inspector, and root-cause breakdowns.
11. **Planner Exception List**: Behavioral shifts, highest-uncertainty SKU-regions, and upcoming forecast-window events.
12. **Data & Report Download**: Submission-readiness scorecard and one-click CSV/JSON export grid.

</details>

---

## Quick Start & Tech Stack

```bash
pip install -r requirements.txt
python run_pipeline.py          # Full pipeline (or --skip-cleaning if manifest hashes match)
pytest -v                       # Schema, invariant, and output verification suite
streamlit run app.py            # Launch 12-view Control Tower at http://localhost:8501
```

| Layer | Technology | Role |
|---|---|---|
| **Core Runtime** | ![Python](https://img.shields.io/badge/Python_3.13-3776AB?style=flat-square&logo=python&logoColor=white) | End-to-end deterministic pipeline orchestration |
| **Forecasting** | ![LightGBM](https://img.shields.io/badge/LightGBM-02569B?style=flat-square) ![CatBoost](https://img.shields.io/badge/CatBoost-FFCC00?style=flat-square) ![XGBoost](https://img.shields.io/badge/XGBoost-189FDD?style=flat-square) | Multi-origin `LGBM (L1/Tw/Poi) + Hurdle + CatBoost + XGBoost` WAPE-optimal ensemble & quantile models |
| **Data & Numerics** | ![Pandas](https://img.shields.io/badge/Pandas_NumPy-150458?style=flat-square&logo=pandas&logoColor=white) ![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white) | Ledger reconciliation, Ridge reconciliation, conformal calibration |
| **Control Tower** | ![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white) ![Plotly](https://img.shields.io/badge/Plotly-3F4F75?style=flat-square&logo=plotly&logoColor=white) | 12-view dark-slate executive planning dashboard |
| **Verification** | ![Pytest](https://img.shields.io/badge/Pytest-0A9EDC?style=flat-square&logo=pytest&logoColor=white) | Schema, invariant, and output integrity test suite |

## Project Structure

```text
Celeris-Demand-Tower/
├── app.py                              # Control Tower entrypoint, filters & view router
├── app_views/                          # Modular 12-view Streamlit UI components
│   ├── helpers.py                      # Plotly theme, correlated rho intervals & charts
│   ├── overview.py                     # Views 1–2: Executive Overview & Data Health
│   ├── eda.py                          # Views 3, 4 & 10: Explorer, Anomalies & Stockouts
│   ├── forecast.py                     # Views 5–7: Accuracy, TreeSHAP, Macro & What-If
│   └── planning.py                     # Views 8, 9, 11 & 12: P90, Lifecycle, Exceptions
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
│   ├── forecasting.py                  # Workstream 4: Backtesting, 6-model WAPE ensemble & TreeSHAP
│   └── postprocess.py                  # Cold-start ramps, Ridge targets & integer recon
├── tests/
│   ├── test_pipeline.py                # Unit, invariant, and output verification suite
│   └── test_app_and_upgrades.py        # 12-view Streamlit AppTest, TreeSHAP & rho tests
├── assets/
│   └── dashboard_preview.gif           # Animated Control Tower preview
├── student_data/                       # Raw ERP & external CSV inputs
└── outputs/                            # Cleaned data, backtests, manifest & submission.csv
```

---

<div align="center">

### Celeris Automobili Industrial · Demand Forecasting & S&OP Control Tower

*"Corrupted ERP History In. Reconciled, Calibrated 19-Month Demand Plan Out."*

[![Footer](https://capsule-render.vercel.app/api?type=rect&color=0:0B0F14,55:1E293B,100:065F46&height=110&section=footer&animation=fadeIn)](https://github.com/khushi-dutta/Celeris-Demand-Tower)

</div>

"""Celeris Automobili Industrial — Demand Forecasting & Planning Control Tower (Streamlit App)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"

st.set_page_config(
    page_title="Celeris Automobili | Demand & Planning Control Tower",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Clean industrial executive styling
st.markdown(
    """
    <style>
    .block-container { padding-top: 3.75rem; padding-bottom: 2.5rem; max-width: 1480px; }
    [data-testid="stMetric"] {
        background: linear-gradient(145deg, rgba(24, 30, 39, 0.94), rgba(13, 17, 23, 0.98));
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 12px;
        padding: 0.85rem 1rem;
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.35);
    }
    [data-testid="stMetricLabel"] {
        font-size: 0.8rem;
        color: #94a3b8;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.03em;
    }
    [data-testid="stMetricValue"] {
        font-size: 1.55rem;
        font-weight: 700;
        color: #f8fafc;
    }
    .section-banner {
        background: linear-gradient(125deg, #11161d 0%, #1a222d 62%, #122620 100%);
        color: #f8fafc;
        padding: 1.1rem 1.35rem;
        border-radius: 14px;
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-left: 4px solid #10b981;
        margin-bottom: 1.15rem;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.4);
    }
    .pill-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        margin-top: 0.65rem;
    }
    .status-pill {
        display: inline-block;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 600;
        background: rgba(148, 163, 184, 0.12);
        color: #e2e8f0;
        border: 1px solid rgba(148, 163, 184, 0.28);
    }
    .status-pill-green {
        background: rgba(16, 185, 129, 0.14);
        color: #6ee7b7;
        border: 1px solid rgba(16, 185, 129, 0.32);
    }
    .insight-card {
        background: rgba(24, 30, 39, 0.78);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-left: 4px solid #10b981;
        border-radius: 10px;
        padding: 0.85rem 1rem;
        height: 100%;
    }
    .insight-card h4 {
        margin: 0 0 0.3rem 0;
        font-size: 0.92rem;
        color: #f8fafc;
    }
    .insight-card p {
        margin: 0;
        font-size: 0.83rem;
        color: #cbd5e1;
        line-height: 1.45;
    }
    .sidebar-brand {
        background: linear-gradient(135deg, rgba(24, 30, 39, 0.92), rgba(16, 185, 129, 0.10));
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-radius: 12px;
        padding: 0.85rem 0.95rem;
        margin-bottom: 0.75rem;
    }
    [data-testid="stDataFrame"] {
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 10px;
        overflow: hidden;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


from app_views.helpers import _aggregate_correlated_intervals, apply_shared_filters
from app_views.overview import render_view_1, render_view_2
from app_views.eda import render_view_3, render_view_4, render_view_10
from app_views.forecast import render_view_5, render_view_6, render_view_7
from app_views.planning import render_view_8, render_view_9, render_view_11, render_view_12

_TRAIN_COLS = [
    "Date",
    "Month",
    "SKU_ID",
    "Product_Family",
    "Region",
    "Sales_Channel",
    "Customer_Name",
    "Units_Sold_Imputed",
    "Unconstrained_Demand",
    "Revenue_USD",
    "Estimated_Lost_Or_Unmet_Units",
    "Primary_Anomaly_Flag",
    "Is_Known_Stockout",
    "Is_Unlisted_Stockout",
]


@st.cache_resource(show_spinner="Loading Control Tower pipeline outputs...")
def load_all_outputs() -> dict:
    train_df = pd.read_csv(OUTPUT_DIR / "train_enriched.csv", usecols=_TRAIN_COLS, low_memory=False)
    fc_df = pd.read_csv(OUTPUT_DIR / "forecast_detailed.csv", low_memory=False)
    dq_rep = json.loads((OUTPUT_DIR / "data_quality_report.json").read_text(encoding="utf-8"))
    anom_sum = json.loads((OUTPUT_DIR / "anomaly_summary.json").read_text(encoding="utf-8"))
    fc_sum = json.loads((OUTPUT_DIR / "forecast_summary.json").read_text(encoding="utf-8"))
    ev_sum = json.loads((OUTPUT_DIR / "ev_shift_analysis.json").read_text(encoding="utf-8"))
    anom_reg = pd.read_csv(OUTPUT_DIR / "anomaly_register.csv", low_memory=False)
    beh_df = pd.read_csv(OUTPUT_DIR / "behavioral_shifts.csv", low_memory=False)
    interm_df = pd.read_csv(OUTPUT_DIR / "sku_region_intermittency.csv", low_memory=False)
    macro_df = pd.read_csv(OUTPUT_DIR / "macro_clean.csv", low_memory=False)
    ll_df = pd.read_csv(OUTPUT_DIR / "macro_lead_lag_analysis.csv", low_memory=False)
    stab_df = pd.read_csv(OUTPUT_DIR / "macro_stability_analysis.csv", low_memory=False)
    bt_metrics = pd.read_csv(OUTPUT_DIR / "backtest_metrics.csv", low_memory=False)
    bt_preds = pd.read_csv(OUTPUT_DIR / "backtest_predictions.csv", low_memory=False)
    stock_df = pd.read_csv(OUTPUT_DIR / "stockouts_clean.csv", low_memory=False)
    sku_df = pd.read_csv(OUTPUT_DIR / "sku_master_clean.csv", low_memory=False)
    events_df = pd.read_csv(OUTPUT_DIR / "events_clean.csv", low_memory=False)
    imp_df = pd.read_csv(OUTPUT_DIR / "model_feature_importance.csv", low_memory=False)
    sub_df = pd.read_csv(OUTPUT_DIR / "submission.csv", low_memory=False)
    drv_path = OUTPUT_DIR / "forecast_drivers.csv"
    drv_df = pd.read_csv(drv_path, low_memory=False) if drv_path.exists() else pd.DataFrame()

    # Precompute metadata & enriched auxiliary tables once at startup
    _sr_meta = (
        train_df.sort_values("Date")
        .groupby(["SKU_ID", "Region"], as_index=False)
        .agg(
            Product_Family=("Product_Family", "first"),
            Customer_Name=("Customer_Name", "last"),
            Sales_Channel=("Sales_Channel", "last"),
        )
    )
    _dsr_meta = train_df[
        ["Date", "SKU_ID", "Region", "Product_Family", "Customer_Name", "Sales_Channel"]
    ].drop_duplicates(["Date", "SKU_ID", "Region"])

    interm_enriched = interm_df.merge(_sr_meta, on=["SKU_ID", "Region"], how="left")
    beh_enriched = beh_df.merge(_sr_meta, on=["SKU_ID", "Region"], how="left") if not beh_df.empty else beh_df
    stock_enriched = stock_df.merge(_dsr_meta, on=["Date", "SKU_ID", "Region"], how="left")

    all_fams = sorted(train_df["Product_Family"].dropna().unique())
    all_skus = sorted(set(train_df["SKU_ID"].unique()) | set(fc_df["SKU_ID"].unique()))
    fam_to_skus = {
        fam: sorted(
            set(train_df.loc[train_df["Product_Family"] == fam, "SKU_ID"].unique())
            | set(fc_df.loc[fc_df["Product_Family"] == fam, "SKU_ID"].unique())
        )
        for fam in all_fams
    }
    all_regs = sorted(train_df["Region"].dropna().unique())
    all_chans = sorted(train_df["Sales_Channel"].dropna().unique())
    all_custs = sorted(train_df["Customer_Name"].dropna().unique())
    total_series = int(fc_df.groupby(["SKU_ID", "Region"]).ngroups)

    return {
        "train": train_df,
        "fc": fc_df,
        "dq": dq_rep,
        "anom_sum": anom_sum,
        "fc_sum": fc_sum,
        "ev_sum": ev_sum,
        "anom_reg": anom_reg,
        "beh": beh_df,
        "interm": interm_df,
        "interm_enriched": interm_enriched,
        "beh_enriched": beh_enriched,
        "stock_enriched": stock_enriched,
        "macro": macro_df,
        "ll": ll_df,
        "stab": stab_df,
        "bt_metrics": bt_metrics,
        "bt_preds": bt_preds,
        "stock": stock_df,
        "sku": sku_df,
        "events": events_df,
        "imp": imp_df,
        "sub": sub_df,
        "drivers": drv_df,
        "all_fams": all_fams,
        "all_skus": all_skus,
        "fam_to_skus": fam_to_skus,
        "all_regs": all_regs,
        "all_chans": all_chans,
        "all_custs": all_custs,
        "total_series": total_series,
    }


if not (OUTPUT_DIR / "submission.csv").exists():
    st.error("Pipeline outputs not found in `outputs/`. Run `python run_pipeline.py` first.")
    st.stop()

data = load_all_outputs()
train_raw_ref = data["train"]
fc_raw_ref = data["fc"]

# ---------------- Sidebar: Shared Filters + View Navigation ----------------
st.sidebar.markdown(
    """
    <div class="sidebar-brand">
      <div style="font-size:1.1rem; font-weight:700; color:#f8fafc;">⚙️ Celeris Control Tower</div>
      <div style="font-size:0.78rem; color:#94a3b8; margin-top:0.2rem;">
        History: 2019-01 → 2026-10<br/>Forecast: 2026-11 → 2028-05
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

view_options = [
    "1. Executive Overview",
    "2. Data Health & Audit",
    "3. Demand Explorer",
    "4. Anomaly Monitor",
    "5. Forecast & Accuracy",
    "6. Macro Lead/Lag & EV Shift",
    "7. What-If Scenario Simulator",
    "8. Procurement Plan P90",
    "9. Lifecycle & Launches",
    "10. Stockouts & Lost Sales",
    "11. Planner Exception List",
    "12. Data & Report Download",
]
selected_view = st.sidebar.radio("Control Tower View", view_options, index=0)

st.sidebar.markdown("---")


def _reset_filters() -> None:
    for k in ("flt_fams", "flt_skus", "flt_regs", "flt_chans", "flt_custs"):
        st.session_state[k] = []


f_hdr_l, f_hdr_r = st.sidebar.columns([1.6, 1])
f_hdr_l.subheader("Global Filters")
f_hdr_r.button("Reset", on_click=_reset_filters, width="stretch", help="Clear all global filters")

all_fams = data["all_fams"]
sel_fams = st.sidebar.multiselect("Product Family", all_fams, default=[], key="flt_fams")

if sel_fams:
    sku_pool = sorted({s for fam in sel_fams for s in data["fam_to_skus"].get(fam, [])})
else:
    sku_pool = data["all_skus"]
sel_skus = st.sidebar.multiselect("SKU ID", sku_pool, default=[], key="flt_skus")

all_regs = data["all_regs"]
sel_regs = st.sidebar.multiselect("Region", all_regs, default=[], key="flt_regs")

all_chans = data["all_chans"]
sel_chans = st.sidebar.multiselect("Sales Channel", all_chans, default=[], key="flt_chans")

all_custs = data["all_custs"]
sel_custs = st.sidebar.multiselect("Customer", all_custs, default=[], key="flt_custs")

tr_f = apply_shared_filters(train_raw_ref, sel_fams, sel_skus, sel_regs, sel_chans, sel_custs)
fc_f = apply_shared_filters(fc_raw_ref, sel_fams, sel_skus, sel_regs, sel_chans, sel_custs)
bt_f = apply_shared_filters(data["bt_preds"], sel_fams, sel_skus, sel_regs, sel_chans, sel_custs)
anom_f = apply_shared_filters(data["anom_reg"], sel_fams, sel_skus, sel_regs, sel_chans, sel_custs)

active_filter_count = sum(len(x) > 0 for x in (sel_fams, sel_skus, sel_regs, sel_chans, sel_custs))
total_series = data["total_series"]
if active_filter_count > 0:
    active_series = int(fc_f.groupby(["SKU_ID", "Region"]).ngroups) if not fc_f.empty else 0
    st.sidebar.info(f"Filters active: {active_filter_count} | Showing {active_series:,} / {total_series:,} forecast series")
else:
    active_series = total_series
    st.sidebar.caption(f"Showing all {total_series:,} forecast series")


ctx = {
    "data": data,
    "tr_f": tr_f,
    "fc_f": fc_f,
    "bt_f": bt_f,
    "anom_f": anom_f,
    "sel_fams": sel_fams,
    "sel_skus": sel_skus,
    "sel_regs": sel_regs,
    "sel_chans": sel_chans,
    "sel_custs": sel_custs,
    "active_filter_count": active_filter_count,
    "active_series": active_series,
    "total_series": total_series,
    "train_raw_ref": train_raw_ref,
    "fc_raw_ref": fc_raw_ref,
}

VIEW_HANDLERS = {
    "1.": render_view_1,
    "2.": render_view_2,
    "3.": render_view_3,
    "4.": render_view_4,
    "5.": render_view_5,
    "6.": render_view_6,
    "7.": render_view_7,
    "8.": render_view_8,
    "9.": render_view_9,
    "10.": render_view_10,
    "11.": render_view_11,
    "12.": render_view_12,
}

prefix = selected_view.split(" ", 1)[0]
VIEW_HANDLERS[prefix](ctx)

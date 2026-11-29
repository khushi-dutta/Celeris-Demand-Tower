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
    .block-container { padding-top: 1.4rem; padding-bottom: 2rem; }
    [data-testid="stMetricValue"] { font-size: 1.65rem; font-weight: 700; }
    .section-banner {
        background: linear-gradient(90deg, #0f172a 0%, #1e293b 100%);
        color: #f8fafc;
        padding: 0.75rem 1.1rem;
        border-radius: 8px;
        border-left: 4px solid #38bdf8;
        margin-bottom: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner="Loading Control Tower pipeline outputs...")
def load_all_outputs() -> dict:
    train_df = pd.read_csv(OUTPUT_DIR / "train_enriched.csv", low_memory=False)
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
    }


def apply_shared_filters(
    df: pd.DataFrame,
    fams: list[str],
    skus: list[str],
    regs: list[str],
    chans: list[str],
    custs: list[str],
) -> pd.DataFrame:
    out = df
    if fams and "Product_Family" in out.columns:
        out = out[out["Product_Family"].isin(fams)]
    if skus and "SKU_ID" in out.columns:
        out = out[out["SKU_ID"].isin(skus)]
    if regs and "Region" in out.columns:
        out = out[out["Region"].isin(regs)]
    if chans and "Sales_Channel" in out.columns:
        out = out[out["Sales_Channel"].isin(chans)]
    if custs and "Customer_Name" in out.columns:
        out = out[out["Customer_Name"].isin(custs)]
    return out


def compute_wape_bias(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    denom = float(np.sum(np.abs(y_true)))
    if denom <= 0:
        return 0.0, 0.0
    return float(np.sum(np.abs(y_true - y_pred)) / denom * 100.0), float(
        np.sum(y_pred - y_true) / denom * 100.0
    )


def add_forecast_divider(fig: go.Figure, forecast_start: str = "2026-11") -> go.Figure:
    fig.add_vline(x=forecast_start, line_dash="dash", line_color="#f59e0b", line_width=2)
    fig.add_annotation(
        x=forecast_start,
        y=1.02,
        yref="paper",
        text="Forecast Start (2026-11 →)",
        showarrow=False,
        font=dict(color="#f59e0b", size=12),
        xanchor="left",
    )
    return fig


if not (OUTPUT_DIR / "submission.csv").exists():
    st.error("Pipeline outputs not found in `outputs/`. Run `python run_pipeline.py` first.")
    st.stop()

data = load_all_outputs()
train_raw_ref = data["train"]
fc_raw_ref = data["fc"]

# Enrich auxiliary tables with metadata so all 5 shared filters work consistently
_sr_meta = (
    train_raw_ref.sort_values("Date")
    .groupby(["SKU_ID", "Region"], as_index=False)
    .agg(
        Product_Family=("Product_Family", "first"),
        Customer_Name=("Customer_Name", "last"),
        Sales_Channel=("Sales_Channel", "last"),
    )
)
_dsr_meta = train_raw_ref[
    ["Date", "SKU_ID", "Region", "Product_Family", "Customer_Name", "Sales_Channel"]
].drop_duplicates(["Date", "SKU_ID", "Region"])

data["interm_enriched"] = data["interm"].merge(_sr_meta, on=["SKU_ID", "Region"], how="left")
data["beh_enriched"] = data["beh"].merge(_sr_meta, on=["SKU_ID", "Region"], how="left") if not data["beh"].empty else data["beh"]
data["stock_enriched"] = data["stock"].merge(_dsr_meta, on=["Date", "SKU_ID", "Region"], how="left")

# ---------------- Sidebar: Shared Filters + View Navigation ----------------
st.sidebar.title("Celeris Control Tower")
st.sidebar.caption("History: 2019-01 → 2026-10 | Forecast: 2026-11 → 2028-05")

view_options = [
    "1. Executive Overview (Both)",
    "2. Data Health (Training)",
    "3. Demand Explorer (Training)",
    "4. Anomaly Monitor (Training)",
    "5. Forecast & Accuracy (Prediction)",
    "6. Macro Lead/Lag & EV Shift (Optional)",
    "7. What-If Scenario Simulator (Optional)",
    "8. Procurement Plan P90 (Optional)",
    "9. Lifecycle & Launches (Optional)",
    "10. Stockouts & Lost Sales (Optional)",
    "11. Planner Exception List (Optional)",
    "12. Data & Report Download (Optional)",
]
selected_view = st.sidebar.radio("Control Tower View", view_options, index=0)

st.sidebar.markdown("---")
st.sidebar.subheader("Global Shared Filters")
all_fams = sorted(train_raw_ref["Product_Family"].dropna().unique())
sel_fams = st.sidebar.multiselect("Product Family", all_fams, default=[])

sku_pool = (
    sorted(
        set(train_raw_ref.loc[train_raw_ref["Product_Family"].isin(sel_fams), "SKU_ID"].unique())
        | set(fc_raw_ref.loc[fc_raw_ref["Product_Family"].isin(sel_fams), "SKU_ID"].unique())
    )
    if sel_fams
    else sorted(set(train_raw_ref["SKU_ID"].unique()) | set(fc_raw_ref["SKU_ID"].unique()))
)
sel_skus = st.sidebar.multiselect("SKU ID", sku_pool, default=[])

all_regs = sorted(train_raw_ref["Region"].dropna().unique())
sel_regs = st.sidebar.multiselect("Region", all_regs, default=[])

all_chans = sorted(train_raw_ref["Sales_Channel"].dropna().unique())
sel_chans = st.sidebar.multiselect("Sales Channel", all_chans, default=[])

all_custs = sorted(train_raw_ref["Customer_Name"].dropna().unique())
sel_custs = st.sidebar.multiselect("Customer", all_custs, default=[])

tr_f = apply_shared_filters(train_raw_ref, sel_fams, sel_skus, sel_regs, sel_chans, sel_custs)
fc_f = apply_shared_filters(fc_raw_ref, sel_fams, sel_skus, sel_regs, sel_chans, sel_custs)
bt_f = apply_shared_filters(data["bt_preds"], sel_fams, sel_skus, sel_regs, sel_chans, sel_custs)
anom_f = apply_shared_filters(data["anom_reg"], sel_fams, sel_skus, sel_regs, sel_chans, sel_custs)

# ---------------- Header ----------------
st.markdown(
    """
    <div class="section-banner">
      <h2 style="margin:0;">Celeris Automobili Industrial — Demand Forecasting & Planning Control Tower</h2>
      <p style="margin:0.2rem 0 0 0; color:#cbd5e1; font-size:0.9rem;">
        End-to-end cleaned history, unconstrained demand reconstruction, macro/event drivers, P10/P50/P90 forecasts, and reconciled S&OP planning.
      </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------- VIEW 1: Executive Overview ----------------
if selected_view.startswith("1."):
    st.subheader("Executive Overview — History to Forecast Continuous Timeline")

    hist_m = (
        tr_f.groupby("Date", as_index=False)
        .agg(
            Shipped_Units=("Units_Sold_Imputed", "sum"),
            Unconstrained_Units=("Unconstrained_Demand", "sum"),
            Revenue_USD=("Revenue_USD", "sum"),
        )
        .sort_values("Date")
    )
    hist_m["Unconstrained_Revenue_USD"] = (
        hist_m["Revenue_USD"]
        * (hist_m["Unconstrained_Units"] / hist_m["Shipped_Units"].replace(0, np.nan)).fillna(1.0)
    )
    fc_m = (
        fc_f.groupby("Date", as_index=False)
        .agg(
            P10=("P10_Forecast", "sum"),
            P50=("P50_Forecast", "sum"),
            P90=("P90_Forecast", "sum"),
            Rev_P50=("Revenue_P50_USD", "sum"),
            Rev_P10=("Revenue_P10_USD", "sum"),
            Rev_P90=("Revenue_P90_USD", "sum"),
        )
        .sort_values("Date")
    )

    tot_19m_u = int(fc_m["P50"].sum())
    tot_19m_p10 = int(fc_m["P10"].sum())
    tot_19m_p90 = int(fc_m["P90"].sum())
    tot_19m_rev = float(fc_m["Rev_P50"].sum())
    last_19m_u = int(hist_m.tail(19)["Unconstrained_Units"].sum()) if len(hist_m) >= 19 else int(hist_m["Unconstrained_Units"].sum())
    growth_pct = ((tot_19m_u / max(last_19m_u, 1)) - 1.0) * 100.0

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("19M Forecast (P50 Units)", f"{tot_19m_u:,}", f"{growth_pct:+.1f}% vs prior 19M")
    c2.metric("19M Forecast Revenue (P50)", f"${tot_19m_rev/1e6:,.2f}M")
    c3.metric("P10 → P90 Range (Units)", f"{tot_19m_p10/1e6:.2f}M – {tot_19m_p90/1e6:.2f}M")
    c4.metric("Active Forecast Series", f"{fc_f.groupby(['SKU_ID','Region']).ngroups:,}")
    c5.metric("Hist. Unmet Stockout Units", f"{int(tr_f['Estimated_Lost_Or_Unmet_Units'].sum()):,}")

    metric_mode = st.radio("Timeline Metric", ["Units", "Revenue (USD)"], horizontal=True)
    fig = go.Figure()
    if metric_mode == "Units":
        fig.add_trace(go.Scatter(x=hist_m["Date"], y=hist_m["Shipped_Units"], name="Shipped Units (Cleaned)", line=dict(color="#64748b", width=1.8, dash="dot")))
        fig.add_trace(go.Scatter(x=hist_m["Date"], y=hist_m["Unconstrained_Units"], name="Unconstrained Demand (History)", line=dict(color="#2563eb", width=2.5)))
        if not hist_m.empty and not fc_m.empty:
            bridge_x = [hist_m["Date"].iloc[-1], fc_m["Date"].iloc[0]]
            bridge_y = [hist_m["Unconstrained_Units"].iloc[-1], fc_m["P50"].iloc[0]]
            fig.add_trace(go.Scatter(x=bridge_x, y=bridge_y, showlegend=False, line=dict(color="#10b981", width=2, dash="dash")))
        fig.add_trace(go.Scatter(x=fc_m["Date"], y=fc_m["P90"], name="P90 Upper", line=dict(width=0), showlegend=False))
        fig.add_trace(go.Scatter(x=fc_m["Date"], y=fc_m["P10"], name="P10–P90 Band", fill="tonexty", fillcolor="rgba(16,185,129,0.18)", line=dict(width=0)))
        fig.add_trace(go.Scatter(x=fc_m["Date"], y=fc_m["P50"], name="Forecast P50 (2026-11 → 2028-05)", line=dict(color="#10b981", width=3)))
        fig.update_yaxes(title_text="Monthly Units")
    else:
        fig.add_trace(go.Scatter(x=hist_m["Date"], y=hist_m["Revenue_USD"], name="Shipped Revenue (USD)", line=dict(color="#64748b", width=1.8, dash="dot")))
        fig.add_trace(go.Scatter(x=hist_m["Date"], y=hist_m["Unconstrained_Revenue_USD"], name="Demand-Valued Revenue (Unconstrained USD)", line=dict(color="#2563eb", width=2.5)))
        if not hist_m.empty and not fc_m.empty:
            fig.add_trace(go.Scatter(x=[hist_m["Date"].iloc[-1], fc_m["Date"].iloc[0]], y=[hist_m["Unconstrained_Revenue_USD"].iloc[-1], fc_m["Rev_P50"].iloc[0]], showlegend=False, line=dict(color="#10b981", width=2, dash="dash")))
        fig.add_trace(go.Scatter(x=fc_m["Date"], y=fc_m["Rev_P90"], line=dict(width=0), showlegend=False))
        fig.add_trace(go.Scatter(x=fc_m["Date"], y=fc_m["Rev_P10"], name="Row-Sum P10–P90 Revenue Band", fill="tonexty", fillcolor="rgba(16,185,129,0.18)", line=dict(width=0)))
        fig.add_trace(go.Scatter(x=fc_m["Date"], y=fc_m["Rev_P50"], name="Forecast Revenue P50", line=dict(color="#10b981", width=3)))
        fig.update_yaxes(title_text="Monthly Revenue (USD)")

    add_forecast_divider(fig)
    fig.update_layout(height=430, hovermode="x unified", margin=dict(l=10, r=10, t=35, b=10))
    st.plotly_chart(fig, width="stretch")

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        fam_mix = fc_f.groupby("Product_Family", as_index=False)["P50_Forecast"].sum().sort_values("P50_Forecast", ascending=True)
        st.plotly_chart(px.bar(fam_mix, x="P50_Forecast", y="Product_Family", orientation="h", title="19M Forecast Mix by Family", color_discrete_sequence=["#0ea5e9"]), width="stretch")
    with col_b:
        reg_mix = fc_f.groupby("Region", as_index=False)["P50_Forecast"].sum().sort_values("P50_Forecast", ascending=True)
        st.plotly_chart(px.bar(reg_mix, x="P50_Forecast", y="Region", orientation="h", title="19M Forecast Mix by Region", color_discrete_sequence=["#10b981"]), width="stretch")
    with col_c:
        ch_mix = fc_f.groupby("Sales_Channel", as_index=False)["P50_Forecast"].sum()
        st.plotly_chart(px.pie(ch_mix, names="Sales_Channel", values="P50_Forecast", hole=0.45, title="19M Forecast Mix by Channel"), width="stretch")

# ---------------- VIEW 2: Data Health ----------------
elif selected_view.startswith("2."):
    st.subheader("Data Health — Raw vs Cleaned Quality Audit")
    dq = data["dq"]
    tr = dq["train"]
    mac = dq["macro_indicators"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Raw Train Rows", f"{tr['raw_rows']:,}")
    c2.metric("Clean Train Rows", f"{tr['clean_rows']:,}", f"{tr['clean_rows'] - tr['raw_rows']:+,} net")
    c3.metric("Duplicate Record_IDs Removed", f"{tr['duplicate_record_ids_removed']:,}")
    c4.metric("Null Regions Remaining", f"{tr['remaining_null_regions']}")

    issue_rows = [
        {"File": "train.csv", "Issue_Type": "Duplicate Record_IDs (Kept Latest Load_Timestamp)", "Rows_Affected": tr["duplicate_record_ids_removed"], "Resolution": "Deduplicated"},
        {"File": "train.csv", "Issue_Type": "Non-Standard Date Formats", "Rows_Affected": tr["bad_date_formats_fixed"], "Resolution": "Parsed to YYYY-MM"},
        {"File": "train.csv", "Issue_Type": "Year/Month Disagreements with Date", "Rows_Affected": tr["year_month_disagreements_fixed"], "Resolution": "Recomputed from authoritative Date"},
        {"File": "train.csv", "Issue_Type": "Transposed Year 2062 -> 2026", "Rows_Affected": tr["transposed_year_2062_to_2026_fixed"], "Resolution": "Fixed to 2026-MM"},
        {"File": "train.csv", "Issue_Type": "Malformed SKU_IDs", "Rows_Affected": tr["sku_id_format_fixed"], "Resolution": "Standardized to FAM-NNN"},
        {"File": "train.csv", "Issue_Type": "Missing Product_Family / SKU_Description", "Rows_Affected": tr["product_family_backfilled"] + tr["sku_description_backfilled"], "Resolution": "Backfilled from sku_master"},
        {"File": "train.csv", "Issue_Type": "Region Label Variants & Typos", "Rows_Affected": tr["region_standardized"], "Resolution": "Standardized to 6 canonical regions"},
        {"File": "train.csv", "Issue_Type": "Missing Region Imputed", "Rows_Affected": tr["missing_regions_imputed"], "Resolution": "Deduced via (Date, SKU) & Customer"},
        {"File": "train.csv", "Issue_Type": "Sales_Channel & Customer_Name Variants", "Rows_Affected": tr["sales_channel_standardized"] + tr["customer_name_standardized"], "Resolution": "Standardized to canonical values"},
        {"File": "train.csv", "Issue_Type": "Negative Units_Sold (Sign-Flips)", "Rows_Affected": tr["negative_units"], "Resolution": "Flipped to positive"},
        {"File": "train.csv", "Issue_Type": "Price Errors (0.00, 100x Cents, 10x, 0.89x EUR)", "Rows_Affected": sum(tr["price_fixes"].values()), "Resolution": "Restored canonical USD price"},
        {"File": "train.csv", "Issue_Type": "Units_Sold Recovered from Revenue / Zero", "Rows_Affected": tr["reconciliation"]["recovered_na_units_from_revenue"] + tr["reconciliation"]["recovered_na_units_zero_revenue"], "Resolution": "Exact reconciliation"},
        {"File": "train.csv", "Issue_Type": "Units / Revenue 10x-100x & Digit Typos", "Rows_Affected": tr["reconciliation"]["fixed_units_10x_100x_errors"] + tr["reconciliation"]["fixed_revenue_10x_100x_errors"] + tr["reconciliation"]["fixed_revenue_digit_typos"], "Resolution": "Reconciled via canonical price & baseline"},
        {"File": "train.csv", "Issue_Type": "ERP Migration Missing Units + Missing Internal Rows", "Rows_Affected": tr["reconciliation"]["remaining_missing_units_erp_migration"] + tr["missing_internal_rows_inserted"], "Resolution": "Inserted & interpolated"},
        {"File": "macro_indicators.csv", "Issue_Type": "Scale/Decimal Shifts, Dup Dates & Missing Cells", "Rows_Affected": mac.get("total_scale_errors_fixed", 0) + mac.get("decimal_shift_count", 0) + mac.get("duplicate_dates", 0) + mac.get("interpolated_cells", 0), "Resolution": "Rescaled, averaged dups & interpolated"},
    ]
    issue_df = pd.DataFrame(issue_rows)
    st.caption("Note: Issue counts above reflect affected cells/checks per category and may overlap when a single row had multiple issues.")
    col_l, col_r = st.columns([1.4, 1])
    with col_l:
        st.plotly_chart(px.bar(issue_df.sort_values("Rows_Affected"), x="Rows_Affected", y="Issue_Type", color="File", orientation="h", title="Data Quality Issues Detected & Resolved (Cell/Check Counts)"), width="stretch")
    with col_r:
        raw_reg_nulls = tr.get("raw_nulls", {}).get("Region", 0)
        rem_dups = int(tr["clean_rows"] - tr.get("unique_date_sku_region", tr["clean_rows"]))
        rem_erp_na = int(tr_f["Units_Sold_Imputed"].isna().sum()) if not tr_f.empty else 0
        comp_df = pd.DataFrame([
            {"Metric": "Null Regions (train)", "Before": raw_reg_nulls, "After": tr["remaining_null_regions"]},
            {"Metric": "Ambiguous Region Imputations", "Before": raw_reg_nulls, "After": tr.get("ambiguous_region_imputations", 0)},
            {"Metric": "Duplicate (Date, SKU, Region) Keys", "Before": tr["duplicate_date_sku_region_removed"], "After": rem_dups},
            {"Metric": "Missing Units_Sold_Imputed", "Before": tr["reconciliation"]["remaining_missing_units_erp_migration"], "After": rem_erp_na},
            {"Metric": "Macro Null Cells", "Before": mac.get("raw_null_cells", sum(mac.get("raw_nulls", {}).values())), "After": mac["clean_nulls"]},
        ])
        st.markdown("#### Before vs After Cleaning Scorecard (Comparable Metrics)")
        st.dataframe(comp_df, width="stretch", hide_index=True)
    st.dataframe(issue_df, width="stretch", hide_index=True)

# ---------------- VIEW 3: Demand Explorer ----------------
elif selected_view.startswith("3."):
    st.subheader("Demand Explorer — Hierarchy, Seasonality, Intermittency & Lifecycle")
    if tr_f.empty:
        st.info("No historical records match the current filter selection.")
    else:
        drill = tr_f.groupby(["Product_Family", "SKU_ID", "Region", "Customer_Name"], as_index=False).agg(
            Total_Unconstrained=("Unconstrained_Demand", "sum"),
            Total_Shipped=("Units_Sold_Imputed", "sum"),
            Total_Revenue=("Revenue_USD", "sum"),
            Zero_Months=("Unconstrained_Demand", lambda s: int((s == 0).sum())),
            Active_Months=("Date", "count"),
        )
        drill["Zero_Pct"] = (drill["Zero_Months"] / drill["Active_Months"] * 100.0).round(1)
        sku_lc = data["sku"][["SKU_ID", "Lifecycle_Status", "Launch_Date", "EOL_Date", "Replaces_SKU"]].drop_duplicates("SKU_ID")
        drill = drill.merge(sku_lc, on="SKU_ID", how="left")
        st.dataframe(drill.sort_values("Total_Unconstrained", ascending=False).head(250), width="stretch", hide_index=True)

        c1, c2 = st.columns(2)
        with c1:
            seas = tr_f.groupby(["Product_Family", "Month"], as_index=False)["Unconstrained_Demand"].mean()
            seas_piv = seas.pivot(index="Product_Family", columns="Month", values="Unconstrained_Demand")
            seas_norm = seas_piv.div(seas_piv.mean(axis=1), axis=0)
            st.plotly_chart(px.imshow(seas_norm, text_auto=".2f", color_continuous_scale="RdYlBu_r", title="Seasonality Index (Mean = 1.0) by Family & Month"), width="stretch")
        with c2:
            int_f = apply_shared_filters(data["interm_enriched"], sel_fams, sel_skus, sel_regs, sel_chans, sel_custs)
            if not int_f.empty:
                st.plotly_chart(
                    px.scatter(
                        int_f, x="ADI", y="CV2", color="Intermittency_Class",
                        hover_data=["SKU_ID", "Region", "Zero_Month_Pct"],
                        title="Syntetos-Boylan Intermittency Classification (ADI vs CV²)",
                        log_x=True,
                    ),
                    width="stretch",
                )

# ---------------- VIEW 4: Anomaly Monitor ----------------
elif selected_view.startswith("4."):
    st.subheader("Anomaly Monitor — Errors vs Real Events & Behavioral Shifts")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Flagged Anomaly Records", f"{len(anom_f):,}")
    c2.metric("Data Errors Fixed", f"{int((anom_f['Category'] == 'Data Error').sum()):,}")
    c3.metric("Supply Constraints", f"{int((anom_f['Category'] == 'Supply Constraint').sum()):,}")
    c4.metric("Real Events / Outliers", f"{int(anom_f['Category'].isin(['Real Event', 'Real Event / Outlier']).sum()):,}")

    # Plot aggregated time series with anomaly breakdown
    ts_anom = tr_f.groupby(["Date", "Primary_Anomaly_Flag"], as_index=False)["Unconstrained_Demand"].sum()
    tot_ts = tr_f.groupby("Date", as_index=False).agg(Unconstrained=("Unconstrained_Demand", "sum"), Shipped=("Units_Sold_Imputed", "sum"))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=tot_ts["Date"], y=tot_ts["Shipped"], name="Shipped (Cleaned)", line=dict(color="#94a3b8", dash="dot")))
    fig.add_trace(go.Scatter(x=tot_ts["Date"], y=tot_ts["Unconstrained"], name="Unconstrained Demand", line=dict(color="#1d4ed8", width=2.4)))
    # Overlay top anomaly markers at SKU-Region level when filtered, or monthly flagged totals
    non_norm = anom_f[anom_f["Category"] != "Data Error"].groupby(["Date", "Anomaly_Type"], as_index=False)["Unconstrained_Demand"].sum()
    if len(sel_skus) == 1 and len(sel_regs) == 1:
        pts = anom_f
        fig.add_trace(
            go.Scatter(
                x=pts["Date"],
                y=pts["Unconstrained_Demand"],
                mode="markers",
                text=pts["Anomaly_Type"] + ": " + pts["Reason"] + "<br>Action: " + pts["Action_Taken"],
                hovertemplate="%{x}<br>Units: %{y}<br>%{text}<extra></extra>",
                name="Flagged Anomalies",
                marker=dict(size=10, color="#ef4444", symbol="diamond"),
            )
        )
    else:
        ev_dates = non_norm.groupby("Date", as_index=False).agg(
            Anomaly_Type=("Anomaly_Type", lambda s: ", ".join(sorted(set(s))[:2]))
        )
        act_dates = (
            anom_f[anom_f["Category"] != "Data Error"]
            .groupby("Date", as_index=False)["Action_Taken"]
            .agg(lambda s: ", ".join(sorted(set(s))[:2]))
        )
        ev_m = tot_ts.merge(ev_dates, on="Date", how="inner").merge(act_dates, on="Date", how="left")
        fig.add_trace(
            go.Scatter(
                x=ev_m["Date"],
                y=ev_m["Unconstrained"],
                mode="markers",
                text=ev_m["Anomaly_Type"] + "<br>Action: " + ev_m["Action_Taken"].fillna(""),
                hovertemplate="%{x}<br>Units: %{y}<br>%{text}<extra></extra>",
                name="Months with Major Events/Stockouts",
                marker=dict(size=8, color="#ef4444"),
            )
        )
    fig.update_layout(height=380, title="Time Series with Flagged Anomalies & Stockout Reconstruction", hovermode="x unified")
    st.plotly_chart(fig, width="stretch")

    tab1, tab2 = st.tabs(["Anomaly Register", "Behavioral Shifts (Ordering Cycles, Customer Switches, Lost Accounts)"])
    with tab1:
        cat_sel = st.multiselect("Filter Anomaly Category", sorted(anom_f["Category"].unique()) if not anom_f.empty else [], default=[])
        show_anom = anom_f[anom_f["Category"].isin(cat_sel)] if cat_sel else anom_f
        st.dataframe(show_anom.head(500), width="stretch", hide_index=True)
    with tab2:
        beh_f = apply_shared_filters(data["beh_enriched"], sel_fams, sel_skus, sel_regs, sel_chans, sel_custs)
        st.dataframe(beh_f, width="stretch", hide_index=True)

# ---------------- VIEW 5: Forecast & Accuracy ----------------
elif selected_view.startswith("5."):
    st.subheader("Forecast & Accuracy — 19-Month Rolling-Origin Backtest & Future Horizon")

    if bt_f.empty:
        st.info("No backtest predictions match the current filter selection.")
    else:
        model_cols = [
            ("Seasonal Naive", "Pred_Seasonal_Naive"),
            ("Moving Average (6M)", "Pred_MA6"),
            ("SBA Intermittent", "Pred_SBA"),
            ("Global LightGBM (Raw)", "Pred_ML"),
            ("Hybrid (LGBM + SBA)", "Pred_Hybrid"),
        ]
        if "Pred_Final_Pipeline" in bt_f.columns:
            model_cols.append(("Final Pipeline (Reconciled)", "Pred_Final_Pipeline"))

        m_rows = []
        for m_name, col in model_cols:
            w, b = compute_wape_bias(bt_f["Actual"].values, bt_f[col].values)
            f1 = bt_f[bt_f["Fold"] == 1]
            f2 = bt_f[bt_f["Fold"] == 2]
            w1, b1 = compute_wape_bias(f1["Actual"].values, f1[col].values) if not f1.empty else (0.0, 0.0)
            w2, b2 = compute_wape_bias(f2["Actual"].values, f2[col].values) if not f2.empty else (0.0, 0.0)
            m_rows.append({
                "Model": m_name,
                "WAPE_Pct": round(w, 2),
                "Bias_Pct": round(b, 2),
                "Fold1_WAPE": round(w1, 2),
                "Fold1_Bias": round(b1, 2),
                "Fold2_WAPE": round(w2, 2),
                "Fold2_Bias": round(b2, 2),
            })
        m_df = pd.DataFrame(m_rows)
        best_row = m_df.sort_values("WAPE_Pct").iloc[0]

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Best Model (Filtered)", best_row["Model"])
        c2.metric("Backtest WAPE (19M Avg)", f"{best_row['WAPE_Pct']:.2f}%")
        c3.metric("Fold 1 Bias (2023-09)", f"{best_row['Fold1_Bias']:+.2f}%")
        c4.metric("Fold 2 Bias (2025-03)", f"{best_row['Fold2_Bias']:+.2f}%")
        c5.metric("Hierarchy Recon Max Diff", f"{data['fc_sum']['hierarchy_reconciliation_max_diff']}")

        st.dataframe(m_df.sort_values("WAPE_Pct"), width="stretch", hide_index=True)

        eval_col = "Pred_Final_Pipeline" if "Pred_Final_Pipeline" in bt_f.columns else "Pred_ML"
        if "Target_Type" in bt_f.columns:
            st.markdown("#### Accuracy by Target Provenance (Observed vs Known Stockout vs Reconstructed)")
            tt_rows = []
            for tt, g in bt_f.groupby("Target_Type"):
                wt, bt_v = compute_wape_bias(g["Actual"].values, g[eval_col].values)
                tt_rows.append({"Target_Type": tt, "Rows": len(g), "WAPE_Pct": round(wt, 2), "Bias_Pct": round(bt_v, 2)})
            st.dataframe(pd.DataFrame(tt_rows), width="stretch", hide_index=True)

        col_a, col_b = st.columns(2)
        with col_a:
            st.plotly_chart(px.bar(m_df.sort_values("WAPE_Pct"), x="Model", y="WAPE_Pct", text="WAPE_Pct", title="19-Month Rolling Backtest WAPE (%) by Model", color="WAPE_Pct", color_continuous_scale="Tealgrn"), width="stretch")
        with col_b:
            h_rows = []
            for h, g in bt_f.groupby("Horizon"):
                w_ml, b_ml = compute_wape_bias(g["Actual"].values, g[eval_col].values)
                w_sn, _ = compute_wape_bias(g["Actual"].values, g["Pred_Seasonal_Naive"].values)
                h_rows.append({"Horizon": int(h), "Final_Pipeline_WAPE": w_ml, "SeasonalNaive_WAPE": w_sn, "Final_Pipeline_Bias": b_ml})
            h_df = pd.DataFrame(h_rows).sort_values("Horizon")
            fig_h = px.line(h_df, x="Horizon", y=["Final_Pipeline_WAPE", "SeasonalNaive_WAPE"], markers=True, title="WAPE (%) by Forecast Horizon (Months 1–19)")
            st.plotly_chart(fig_h, width="stretch")

        st.markdown("#### Forecast Accuracy Across Hierarchy Levels (19-Month Rolling Backtest)")
        ladder_specs = [
            ("SKU × Region × Month (Row Grain)", ["Fold", "Date", "SKU_ID", "Region"]),
            ("SKU × Month (Global SKU)", ["Fold", "Date", "SKU_ID"]),
            ("Product Family × Region × Month", ["Fold", "Date", "Product_Family", "Region"]),
            ("Region × Month", ["Fold", "Date", "Region"]),
            ("Product Family × Month", ["Fold", "Date", "Product_Family"]),
            ("Global Total × Month", ["Fold", "Date"]),
        ]
        ladder_rows = []
        for lvl_name, grp_cols in ladder_specs:
            if all(c in bt_f.columns for c in grp_cols):
                g_lvl = bt_f.groupby(grp_cols, as_index=False)[["Actual", eval_col, "Pred_Seasonal_Naive"]].sum()
                w_ml, b_ml = compute_wape_bias(g_lvl["Actual"].values, g_lvl[eval_col].values)
                w_sn, _ = compute_wape_bias(g_lvl["Actual"].values, g_lvl["Pred_Seasonal_Naive"].values)
                ladder_rows.append({
                    "Aggregation Level": lvl_name,
                    "Final Pipeline WAPE (%)": round(w_ml, 2),
                    "Bias (%)": round(b_ml, 2),
                    "Seasonal Naive WAPE (%)": round(w_sn, 2),
                })
        st.dataframe(pd.DataFrame(ladder_rows), width="stretch", hide_index=True)

        col_c, col_d, col_e = st.columns(3)
        with col_c:
            fam_acc = [
                {"Product_Family": fam, **dict(zip(["WAPE_Pct", "Bias_Pct"], compute_wape_bias(g["Actual"].values, g[eval_col].values)))}
                for fam, g in bt_f.groupby("Product_Family")
            ]
            st.dataframe(pd.DataFrame(fam_acc).sort_values("WAPE_Pct").round(2), width="stretch", hide_index=True)
        with col_d:
            reg_acc = [
                {"Region": reg, **dict(zip(["WAPE_Pct", "Bias_Pct"], compute_wape_bias(g["Actual"].values, g[eval_col].values)))}
                for reg, g in bt_f.groupby("Region")
            ]
            st.dataframe(pd.DataFrame(reg_acc).sort_values("WAPE_Pct").round(2), width="stretch", hide_index=True)
        with col_e:
            int_acc = [
                {"Intermittency_Class": ic, **dict(zip(["WAPE_Pct", "Bias_Pct"], compute_wape_bias(g["Actual"].values, g[eval_col].values)))}
                for ic, g in bt_f.groupby("Intermittency_Class")
            ]
            st.dataframe(pd.DataFrame(int_acc).sort_values("WAPE_Pct").round(2), width="stretch", hide_index=True)

    # Continuous History + Backtest Fold 2 + Forecast Timeline
    hist_tot = tr_f.groupby("Date", as_index=False)["Unconstrained_Demand"].sum()
    bt_fold2 = bt_f[bt_f["Fold"] == 2].groupby("Date", as_index=False)["Pred_ML"].sum() if not bt_f.empty else pd.DataFrame()
    fc_tot = fc_f.groupby("Date", as_index=False)[["P10_Forecast", "P50_Forecast", "P90_Forecast"]].sum()
    fig_fc = go.Figure()
    fig_fc.add_trace(go.Scatter(x=hist_tot["Date"], y=hist_tot["Unconstrained_Demand"], name="Actual Unconstrained", line=dict(color="#2563eb", width=2.2)))
    if not bt_fold2.empty:
        fig_fc.add_trace(go.Scatter(x=bt_fold2["Date"], y=bt_fold2["Pred_ML"], name="Fold-2 Backtest Pred (2025-04→2026-10)", line=dict(color="#f97316", dash="dot", width=2)))
    fig_fc.add_trace(go.Scatter(x=fc_tot["Date"], y=fc_tot["P90_Forecast"], line=dict(width=0), showlegend=False))
    fig_fc.add_trace(go.Scatter(x=fc_tot["Date"], y=fc_tot["P10_Forecast"], name="P10–P90 Interval", fill="tonexty", fillcolor="rgba(16,185,129,0.2)", line=dict(width=0)))
    fig_fc.add_trace(go.Scatter(x=fc_tot["Date"], y=fc_tot["P50_Forecast"], name="Forecast P50", line=dict(color="#10b981", width=3)))
    add_forecast_divider(fig_fc)
    fig_fc.update_layout(height=400, title="Actuals vs Backtest vs Future Forecast (P10/P50/P90)", hovermode="x unified")
    st.plotly_chart(fig_fc, width="stretch")

# ---------------- VIEW 6: Macro Lead/Lag & EV Shift ----------------
elif selected_view.startswith("6."):
    st.subheader("Macroeconomic Lead/Lag Structure, Temporal Stability & EV Transition")
    ll_df = data["ll"]
    stab_df = data["stab"]

    c1, c2 = st.columns(2)
    with c1:
        fam_sel = st.selectbox("Select Product Family for Lag Profile", sorted(ll_df["Product_Family"].unique()))
        sub_ll = ll_df[ll_df["Product_Family"] == fam_sel].pivot(index="Indicator", columns="Lag_Months", values="Level_Corr")
        st.plotly_chart(px.imshow(sub_ll, text_auto=".2f", color_continuous_scale="RdBu", zmin=-1, zmax=1, title=f"Lead/Lag Correlation Heatmap — {fam_sel}"), width="stretch")
    with c2:
        best_lag_piv = stab_df.pivot(index="Product_Family", columns="Indicator", values="Overall_Best_Lag")
        st.plotly_chart(px.imshow(best_lag_piv, text_auto=True, color_continuous_scale="Viridis", title="Optimal Macro Lead Time (Months) by Family & Indicator"), width="stretch")

    st.markdown("#### Temporal Stability of Lag Structure (2019–2022 vs 2023–2026)")
    st.dataframe(stab_df, width="stretch", hide_index=True)

    # EV vs ICE Structural Shift
    pt_df = pd.DataFrame(data["ev_sum"]["powertrain_monthly_totals"])
    fig_ev = px.line(pt_df, x="Date", y=[c for c in ["EV", "ICE", "Universal"] if c in pt_df.columns], title="Structural Powertrain Transition: EV Surge vs ICE Decline")
    st.plotly_chart(fig_ev, width="stretch")

# ---------------- VIEW 7: What-If Scenario Simulator ----------------
elif selected_view.startswith("7."):
    st.subheader("What-If Scenario Simulator — Illustrative Macro & Price Sensitivity")
    st.warning(
        "Scenario assumptions below apply signed, user-configurable elasticity multipliers around the baseline P50 forecast. "
        "These are illustrative planning sensitivities, not a full LightGBM re-run."
    )

    c1, c2, c3, c4 = st.columns(4)
    pmi_delta = c1.slider("ISM Manufacturing PMI (Δ pts)", -8.0, 8.0, -3.0, 0.5)
    orders_delta = c2.slider("New Vehicle Orders Index (Δ pts)", -15.0, 15.0, 0.0, 1.0)
    ev_delta = c3.slider("EV Adoption Index (Δ pts)", -10.0, 15.0, 0.0, 1.0)
    price_delta = c4.slider("Extra Price Hike / Surcharge (%)", -5.0, 10.0, 0.0, 0.5)

    with st.expander("Assumed Elasticity Parameters (Editable)"):
        ec1, ec2, ec3, ec4 = st.columns(4)
        pmi_elast = ec1.number_input("PMI Sensitivity / pt", value=0.012, step=0.002, format="%.3f")
        ord_elast = ec2.number_input("Orders Sensitivity / pt", value=0.005, step=0.001, format="%.3f")
        ev_elast = ec3.number_input("EV Adoption Sensitivity / pt", value=0.015, step=0.002, format="%.3f")
        price_elast = ec4.number_input("Price Volume Elasticity", value=-0.35, step=0.05, format="%.2f")

    stab_df = data["stab"]
    pmi_corr = stab_df[stab_df["Indicator"] == "ISM_Manufacturing_PMI"].set_index("Product_Family")["Overall_Corr"].to_dict()
    ord_corr = stab_df[stab_df["Indicator"] == "New_Vehicle_Orders_Index"].set_index("Product_Family")["Overall_Corr"].to_dict()

    sim_df = fc_f.copy()
    if sim_df.empty:
        st.info("No forecast rows match the current filter selection.")
    else:
        # Preserve signed correlation direction (do not discard sign with abs)
        fam_pmi_mult = sim_df["Product_Family"].map(lambda f: 1.0 + pmi_elast * pmi_delta * float(pmi_corr.get(f, 0.5)))
        fam_ord_mult = sim_df["Product_Family"].map(lambda f: 1.0 + ord_elast * orders_delta * float(ord_corr.get(f, 0.5)))
        ev_mult = np.where(
            sim_df["Powertrain_Application"] == "EV",
            1.0 + ev_elast * ev_delta,
            np.where(sim_df["Powertrain_Application"] == "ICE", 1.0 - (ev_elast * 0.5) * ev_delta, 1.0),
        )
        price_vol_mult = 1.0 + (price_elast / 100.0) * price_delta

        sim_df["Scenario_Units"] = np.round(
            sim_df["P50_Forecast"] * fam_pmi_mult * fam_ord_mult * ev_mult * price_vol_mult
        ).clip(lower=0).astype(int)
        sim_df["Scenario_Revenue"] = sim_df["Scenario_Units"] * sim_df["Unit_Price_USD_Est"] * (1.0 + price_delta / 100.0)

        base_u = int(sim_df["P50_Forecast"].sum())
        scen_u = int(sim_df["Scenario_Units"].sum())
        base_r = float(sim_df["Revenue_P50_USD"].sum())
        scen_r = float(sim_df["Scenario_Revenue"].sum())

        m1, m2, m3 = st.columns(3)
        m1.metric("Baseline 19M Units (P50)", f"{base_u:,}")
        m2.metric("Scenario 19M Units", f"{scen_u:,}", f"{scen_u - base_u:+,} ({(scen_u/max(base_u,1)-1)*100:+.2f}%)")
        m3.metric("Scenario 19M Revenue", f"${scen_r/1e6:,.2f}M", f"${(scen_r-base_r)/1e6:+.2f}M")

        comp_m = sim_df.groupby("Date", as_index=False)[["P50_Forecast", "Scenario_Units"]].sum()
        fig_s = px.line(comp_m, x="Date", y=["P50_Forecast", "Scenario_Units"], markers=True, title="Baseline P50 vs What-If Scenario Monthly Trajectory")
        st.plotly_chart(fig_s, width="stretch")

# ---------------- VIEW 8: Procurement Plan (P90) ----------------
elif selected_view.startswith("8."):
    st.subheader("Procurement & Capacity Plan — P50 Base vs SKU-Level P90 Procurement Buffer")
    st.caption("Note: Summed row-level P90 values represent a SKU-level procurement buffer, not a calibrated aggregate portfolio quantile.")
    proc_m = fc_f.groupby("Date", as_index=False).agg(
        P50_Units=("P50_Forecast", "sum"),
        P90_Units=("P90_Forecast", "sum"),
        P50_Spend=("Revenue_P50_USD", "sum"),
        P90_Spend=("Revenue_P90_USD", "sum"),
    )
    proc_m["Safety_Buffer_Units"] = proc_m["P90_Units"] - proc_m["P50_Units"]

    c1, c2, c3 = st.columns(3)
    c1.metric("19M Base Procurement (P50)", f"{int(proc_m['P50_Units'].sum()):,}")
    c2.metric("19M Buffered Sum (Row P90)", f"{int(proc_m['P90_Units'].sum()):,}")
    c3.metric("Total Safety Buffer Units", f"{int(proc_m['Safety_Buffer_Units'].sum()):,}")

    st.plotly_chart(px.bar(proc_m, x="Date", y=["P50_Units", "Safety_Buffer_Units"], title="Monthly Procurement Schedule: Base P50 + P90 Buffer"), width="stretch")

    sku_proc = fc_f.groupby(["SKU_ID", "Product_Family", "Region"], as_index=False).agg(
        P50_Total=("P50_Forecast", "sum"),
        P90_Total=("P90_Forecast", "sum"),
        Peak_Month_P90=("P90_Forecast", "max"),
    )
    sku_proc["Buffer_Units"] = sku_proc["P90_Total"] - sku_proc["P50_Total"]
    st.dataframe(sku_proc.sort_values("Buffer_Units", ascending=False).head(200), width="stretch", hide_index=True)

# ---------------- VIEW 9: Lifecycle & Launches ----------------
elif selected_view.startswith("9."):
    st.subheader("Product Lifecycle, EOL Sunset & New Launch Transitions (Replaces_SKU)")
    sku_m = data["sku"]
    repl_skus = sku_m[sku_m["Replaces_SKU"].notna() | (sku_m["Lifecycle_Status"] != "Active")]
    st.dataframe(repl_skus, width="stretch", hide_index=True)

    pairs = [("PMP-003", "PMP-020"), ("PTC-005", "PTC-029"), ("THM-001", "THM-012")]
    pair_choice = st.selectbox("Inspect Forecast-Window Replacement Pair", [f"{a} (EOL) → {b} (New Launch)" for a, b in pairs])
    old_s, new_s = pairs[[f"{a} (EOL) → {b} (New Launch)" for a, b in pairs].index(pair_choice)]

    h_sub = data["train"][data["train"]["SKU_ID"].isin([old_s, new_s])].groupby(["Date", "SKU_ID"], as_index=False)["Unconstrained_Demand"].sum().rename(columns={"Unconstrained_Demand": "Units"})
    f_sub = data["fc"][data["fc"]["SKU_ID"].isin([old_s, new_s])].groupby(["Date", "SKU_ID"], as_index=False)["P50_Forecast"].sum().rename(columns={"P50_Forecast": "Units"})
    comb = pd.concat([h_sub, f_sub], ignore_index=True).sort_values("Date")
    fig_lc = px.line(comb, x="Date", y="Units", color="SKU_ID", markers=True, title=f"Lifecycle Transition: {old_s} → {new_s}")
    add_forecast_divider(fig_lc)
    st.plotly_chart(fig_lc, width="stretch")

# ---------------- VIEW 10: Stockouts & Lost Sales ----------------
elif selected_view.startswith("10."):
    st.subheader("Supply Constraints — Known Stockouts vs Inferred Unlisted Stockouts")
    st_f = apply_shared_filters(data["stock_enriched"], sel_fams, sel_skus, sel_regs, sel_chans, sel_custs)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Known Stockout Events", f"{int(tr_f['Is_Known_Stockout'].sum()):,}")
    c2.metric("Inferred Unlisted Stockouts", f"{int(tr_f['Is_Unlisted_Stockout'].sum()):,}")
    c3.metric("Reported Lost Units", f"{int(st_f['Lost_Units'].sum()):,}")
    c4.metric("Total Reconstructed Unmet Units", f"{int(tr_f['Estimated_Lost_Or_Unmet_Units'].sum()):,}")

    col_a, col_b = st.columns(2)
    with col_a:
        rsn = st_f.groupby("Reason", as_index=False)["Lost_Units"].sum().sort_values("Lost_Units", ascending=True)
        st.plotly_chart(px.bar(rsn, x="Lost_Units", y="Reason", orientation="h", title="Lost Units by Stockout Root Cause", color_discrete_sequence=["#ef4444"]), width="stretch")
    with col_b:
        unmet_m = tr_f.groupby("Date", as_index=False)["Estimated_Lost_Or_Unmet_Units"].sum()
        st.plotly_chart(px.area(unmet_m, x="Date", y="Estimated_Lost_Or_Unmet_Units", title="Monthly Reconstructed Unmet Demand (Known + Unlisted)", color_discrete_sequence=["#f97316"]), width="stretch")

# ---------------- VIEW 11: Planner Exception List ----------------
elif selected_view.startswith("11."):
    st.subheader("Actionable Planner Exception Queue")
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("#### Behavioral Shifts (Lost Accounts, Cycle Changes, Customer Switches)")
        beh_f = apply_shared_filters(data["beh_enriched"], sel_fams, sel_skus, sel_regs, sel_chans, sel_custs)
        st.dataframe(beh_f, width="stretch", hide_index=True)
    with col_b:
        st.markdown("#### Upcoming Forecast-Window Business Events")
        ev_fut = data["events"][data["events"]["End_YM_Filled"] >= "2026-11"]
        st.dataframe(ev_fut[["Event_ID", "Start_Date", "End_Date", "Scope_Type", "Scope_Value", "Event_Type", "Description"]], width="stretch", hide_index=True)

    st.markdown("#### High-Uncertainty Forecast SKUs (Widest P90 – P10 Spread)")
    unc = fc_f.groupby(["SKU_ID", "Product_Family", "Region"], as_index=False).agg(
        P10=("P10_Forecast", "sum"), P50=("P50_Forecast", "sum"), P90=("P90_Forecast", "sum")
    )
    unc["Spread_Units"] = unc["P90"] - unc["P10"]
    unc["Rel_Uncertainty_Pct"] = (unc["Spread_Units"] / unc["P50"].replace(0, np.nan) * 100.0).round(1)
    st.dataframe(unc.sort_values("Spread_Units", ascending=False).head(100), width="stretch", hide_index=True)

# ---------------- VIEW 12: Data & Report Download ----------------
elif selected_view.startswith("12."):
    st.subheader("Export Pipeline Outputs & Reports")
    st.write("All figures in this Control Tower are loaded directly from `outputs/`. Download key deliverables below:")
    downloads = [
        ("submission.csv", "Submission CSV (test.csv forecasts)", "text/csv"),
        ("forecast_detailed.csv", "Detailed Forecasts (P10/P50/P90 & Revenue)", "text/csv"),
        ("anomaly_register.csv", "Anomaly Register (Errors, Events, Stockouts)", "text/csv"),
        ("behavioral_shifts.csv", "Behavioral Shifts (Cycles, Switches, Dormant)", "text/csv"),
        ("backtest_metrics.csv", "19-Month Rolling Backtest Metrics", "text/csv"),
        ("macro_lead_lag_analysis.csv", "Macro Lead/Lag Cross-Correlations", "text/csv"),
        ("data_quality_report.json", "Machine-Readable Data Quality Report (JSON)", "application/json"),
    ]
    for fname, label, mime in downloads:
        fpath = OUTPUT_DIR / fname
        if fpath.exists():
            st.download_button(
                label=f"Download {label} ({fname})",
                data=fpath.read_bytes(),
                file_name=fname,
                mime=mime,
            )

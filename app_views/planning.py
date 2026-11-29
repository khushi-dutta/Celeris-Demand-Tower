"""Control Tower view module."""
from __future__ import annotations
import json
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from app_views.helpers import (
    OUTPUT_DIR,
    _aggregate_correlated_intervals,
    add_forecast_divider,
    apply_shared_filters,
    build_shipments_vs_reconstructed_chart,
    compute_wape_bias,
    style_plotly,
)


def render_view_8(ctx: dict) -> None:
    data = ctx["data"]
    tr_f = ctx["tr_f"]
    fc_f = ctx["fc_f"]
    bt_f = ctx["bt_f"]
    anom_f = ctx["anom_f"]
    sel_fams = ctx["sel_fams"]
    sel_skus = ctx["sel_skus"]
    sel_regs = ctx["sel_regs"]
    sel_chans = ctx["sel_chans"]
    sel_custs = ctx["sel_custs"]
    active_filter_count = ctx["active_filter_count"]
    active_series = ctx["active_series"]
    total_series = ctx["total_series"]
    train_raw_ref = ctx["train_raw_ref"]
    fc_raw_ref = ctx["fc_raw_ref"]
    st.subheader("Procurement & Capacity Plan — P50 Base vs SKU-Level P90 Buffer")
    st.caption("Summed row-level P90 values represent a SKU-level procurement safety buffer, not a calibrated aggregate portfolio quantile.")
    proc_m = fc_f.groupby("Date", as_index=False).agg(
        P50_Units=("P50_Forecast", "sum"),
        P90_Units=("P90_Forecast", "sum"),
        P50_Spend=("Revenue_P50_USD", "sum"),
        P90_Spend=("Revenue_P90_USD", "sum"),
    )
    proc_m["Safety_Buffer_Units"] = proc_m["P90_Units"] - proc_m["P50_Units"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("19M Base Procurement (P50)", f"{int(proc_m['P50_Units'].sum()):,}")
    c2.metric("19M Buffered Sum (Row P90)", f"{int(proc_m['P90_Units'].sum()):,}")
    c3.metric("Total Safety Buffer Units", f"{int(proc_m['Safety_Buffer_Units'].sum()):,}")
    c4.metric("19M Buffered Spend (P90)", f"${proc_m['P90_Spend'].sum()/1e6:,.2f}M")

    fig_proc = px.bar(
        proc_m,
        x="Date",
        y=["P50_Units", "Safety_Buffer_Units"],
        title="Monthly Procurement Schedule: Base P50 + P90 Safety Buffer",
        color_discrete_map={"P50_Units": "#0ea5e9", "Safety_Buffer_Units": "#f59e0b"},
    )
    fam_buf = fc_f.groupby("Product_Family", as_index=False).agg(P50=("P50_Forecast", "sum"), P90=("P90_Forecast", "sum"))
    fam_buf["Safety_Buffer"] = fam_buf["P90"] - fam_buf["P50"]
    fig_fbuf = px.bar(
        fam_buf.sort_values("Safety_Buffer", ascending=True),
        x="Safety_Buffer",
        y="Product_Family",
        orientation="h",
        title="19M P90 Safety Buffer by Product Family",
        color_discrete_sequence=["#f59e0b"],
    )
    pc_l, pc_r = st.columns([1.3, 1])
    with pc_l:
        st.plotly_chart(style_plotly(fig_proc, height=380, hovermode="x unified"), width="stretch")
    with pc_r:
        st.plotly_chart(style_plotly(fig_fbuf, height=380), width="stretch")

    sku_proc = fc_f.groupby(["SKU_ID", "Product_Family", "Region"], as_index=False).agg(
        P50_Total=("P50_Forecast", "sum"),
        P90_Total=("P90_Forecast", "sum"),
        Peak_Month_P90=("P90_Forecast", "max"),
    )
    sku_proc["Buffer_Units"] = sku_proc["P90_Total"] - sku_proc["P50_Total"]
    sku_proc_sorted = sku_proc.sort_values("Buffer_Units", ascending=False)
    st.markdown("#### Top SKU-Region Procurement Buffer Schedule")
    st.dataframe(
        sku_proc_sorted.head(200),
        width="stretch",
        hide_index=True,
        column_config={
            "P50_Total": st.column_config.NumberColumn("P50 Total", format="%,d"),
            "P90_Total": st.column_config.NumberColumn("P90 Total", format="%,d"),
            "Peak_Month_P90": st.column_config.NumberColumn("Peak Month P90", format="%,d"),
            "Buffer_Units": st.column_config.NumberColumn("Buffer Units", format="%,d"),
        },
    )



def render_view_9(ctx: dict) -> None:
    data = ctx["data"]
    tr_f = ctx["tr_f"]
    fc_f = ctx["fc_f"]
    bt_f = ctx["bt_f"]
    anom_f = ctx["anom_f"]
    sel_fams = ctx["sel_fams"]
    sel_skus = ctx["sel_skus"]
    sel_regs = ctx["sel_regs"]
    sel_chans = ctx["sel_chans"]
    sel_custs = ctx["sel_custs"]
    active_filter_count = ctx["active_filter_count"]
    active_series = ctx["active_series"]
    total_series = ctx["total_series"]
    train_raw_ref = ctx["train_raw_ref"]
    fc_raw_ref = ctx["fc_raw_ref"]
    st.subheader("Product Lifecycle, EOL Sunset & New Launch Transitions (Replaces_SKU)")
    sku_m = data["sku"]
    repl_skus = sku_m[sku_m["Replaces_SKU"].notna() | (sku_m["Lifecycle_Status"] != "Active")]

    lc_l, lc_r = st.columns([1, 1.5])
    with lc_l:
        lc_cnt = sku_m.groupby("Lifecycle_Status", as_index=False).size().rename(columns={"size": "SKUs"})
        fig_lcs = px.pie(lc_cnt, names="Lifecycle_Status", values="SKUs", hole=0.48, title="SKU Portfolio by Lifecycle Status", color_discrete_sequence=["#10b981", "#f59e0b", "#ef4444", "#38bdf8"])
        st.plotly_chart(style_plotly(fig_lcs, height=380), width="stretch")
    with lc_r:
        pairs = [("PMP-003", "PMP-020"), ("PTC-005", "PTC-029"), ("THM-001", "THM-012")]
        pair_choice = st.selectbox("Inspect Forecast-Window Replacement Pair", [f"{a} (EOL) → {b} (New Launch)" for a, b in pairs])
        old_s, new_s = pairs[[f"{a} (EOL) → {b} (New Launch)" for a, b in pairs].index(pair_choice)]

        h_sub = data["train"][data["train"]["SKU_ID"].isin([old_s, new_s])].groupby(["Date", "SKU_ID"], as_index=False)["Unconstrained_Demand"].sum().rename(columns={"Unconstrained_Demand": "Units"})
        f_sub = data["fc"][data["fc"]["SKU_ID"].isin([old_s, new_s])].groupby(["Date", "SKU_ID"], as_index=False)["P50_Forecast"].sum().rename(columns={"P50_Forecast": "Units"})
        comb = pd.concat([h_sub, f_sub], ignore_index=True).sort_values("Date")
        fig_lc = px.line(
            comb,
            x="Date",
            y="Units",
            color="SKU_ID",
            markers=True,
            title=f"Lifecycle Transition: {old_s} → {new_s}",
            color_discrete_map={old_s: "#ef4444", new_s: "#10b981"},
        )
        add_forecast_divider(fig_lc)
        st.plotly_chart(style_plotly(fig_lc, height=340, hovermode="x unified"), width="stretch")

    st.markdown("#### Non-Active & Replacement SKUs")
    st.dataframe(repl_skus, width="stretch", hide_index=True)



def render_view_11(ctx: dict) -> None:
    data = ctx["data"]
    tr_f = ctx["tr_f"]
    fc_f = ctx["fc_f"]
    bt_f = ctx["bt_f"]
    anom_f = ctx["anom_f"]
    sel_fams = ctx["sel_fams"]
    sel_skus = ctx["sel_skus"]
    sel_regs = ctx["sel_regs"]
    sel_chans = ctx["sel_chans"]
    sel_custs = ctx["sel_custs"]
    active_filter_count = ctx["active_filter_count"]
    active_series = ctx["active_series"]
    total_series = ctx["total_series"]
    train_raw_ref = ctx["train_raw_ref"]
    fc_raw_ref = ctx["fc_raw_ref"]
    st.subheader("Actionable Planner Exception Queue")
    beh_f = apply_shared_filters(data["beh_enriched"], sel_fams, sel_skus, sel_regs, sel_chans, sel_custs)
    unc = fc_f.groupby(["SKU_ID", "Product_Family", "Region"], as_index=False).agg(
        P10=("P10_Forecast", "sum"), P50=("P50_Forecast", "sum"), P90=("P90_Forecast", "sum")
    )
    unc["Spread_Units"] = unc["P90"] - unc["P10"]
    unc["Rel_Uncertainty_Pct"] = (unc["Spread_Units"] / unc["P50"].replace(0, np.nan) * 100.0).round(1)
    unc_sorted = unc.sort_values("Spread_Units", ascending=False)

    ec_l, ec_r = st.columns(2)
    with ec_l:
        if not beh_f.empty:
            sh_cnt = beh_f.groupby("Shift_Type", as_index=False).size().rename(columns={"size": "Series"})
            fig_sh = px.bar(sh_cnt.sort_values("Series", ascending=True), x="Series", y="Shift_Type", orientation="h", title="Detected Behavioral Shifts by Type", color_discrete_sequence=["#a855f7"])
            st.plotly_chart(style_plotly(fig_sh, height=340), width="stretch")
    with ec_r:
        if not unc_sorted.empty:
            top_u = unc_sorted.head(12).copy()
            top_u["SKU_Region"] = top_u["SKU_ID"] + " (" + top_u["Region"] + ")"
            fig_u = px.bar(top_u.sort_values("Spread_Units", ascending=True), x="Spread_Units", y="SKU_Region", orientation="h", title="Top 12 Highest-Uncertainty SKU-Regions (P90–P10)", color_discrete_sequence=["#f59e0b"])
            st.plotly_chart(style_plotly(fig_u, height=340), width="stretch")

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("#### Behavioral Shifts (Lost Accounts, Cycle Changes, Customer Switches)")
        st.dataframe(beh_f, width="stretch", hide_index=True)
    with col_b:
        st.markdown("#### Upcoming Forecast-Window Business Events")
        ev_fut = data["events"][data["events"]["End_YM_Filled"] >= "2026-11"]
        st.dataframe(ev_fut[["Event_ID", "Start_Date", "End_Date", "Scope_Type", "Scope_Value", "Event_Type", "Description"]], width="stretch", hide_index=True)

    st.markdown("#### High-Uncertainty Forecast SKUs (Widest P90 – P10 Spread)")
    st.dataframe(
        unc_sorted.head(100),
        width="stretch",
        hide_index=True,
        column_config={
            "P10": st.column_config.NumberColumn("P10", format="%,d"),
            "P50": st.column_config.NumberColumn("P50", format="%,d"),
            "P90": st.column_config.NumberColumn("P90", format="%,d"),
            "Spread_Units": st.column_config.NumberColumn("P90–P10 Spread", format="%,d"),
            "Rel_Uncertainty_Pct": st.column_config.NumberColumn("Rel. Uncertainty", format="%.1f%%"),
        },
    )



def render_view_12(ctx: dict) -> None:
    data = ctx["data"]
    tr_f = ctx["tr_f"]
    fc_f = ctx["fc_f"]
    bt_f = ctx["bt_f"]
    anom_f = ctx["anom_f"]
    sel_fams = ctx["sel_fams"]
    sel_skus = ctx["sel_skus"]
    sel_regs = ctx["sel_regs"]
    sel_chans = ctx["sel_chans"]
    sel_custs = ctx["sel_custs"]
    active_filter_count = ctx["active_filter_count"]
    active_series = ctx["active_series"]
    total_series = ctx["total_series"]
    train_raw_ref = ctx["train_raw_ref"]
    fc_raw_ref = ctx["fc_raw_ref"]
    st.subheader("Export Pipeline Outputs & Forecast Integrity")

    sub_df = data["sub"]
    pred_col = [c for c in sub_df.columns if c not in ("ID", "Date", "SKU_ID", "Region")][-1] if not sub_df.empty else None
    min_val = float(sub_df[pred_col].min()) if pred_col else 0.0
    sc1, sc2, sc3, sc4 = st.columns(4)
    sc1.metric("Forecast Rows", f"{len(sub_df):,}")
    sc2.metric("Missing / Null Values", f"{int(sub_df.isna().sum().sum())}")
    sc3.metric("Min Forecast Value", f"{min_val:,.2f}")
    sc4.metric("Hierarchy Recon Max Diff", f"{data['fc_sum'].get('hierarchy_reconciliation_max_diff', 0.0)}")

    st.write("All figures in this Control Tower are loaded directly from `outputs/`. Download key deliverables below:")
    downloads = [
        ("submission.csv", "Final Forecast CSV (test.csv horizon)", "text/csv"),
        ("forecast_detailed.csv", "Detailed Forecasts (P10/P50/P90 & Revenue)", "text/csv"),
        ("anomaly_register.csv", "Anomaly Register (Errors, Events, Stockouts)", "text/csv"),
        ("behavioral_shifts.csv", "Behavioral Shifts (Cycles, Switches, Dormant)", "text/csv"),
        ("backtest_metrics.csv", "19-Month Rolling Backtest Metrics", "text/csv"),
        ("macro_lead_lag_analysis.csv", "Macro Lead/Lag Cross-Correlations", "text/csv"),
        ("data_quality_report.json", "Machine-Readable Data Quality Report (JSON)", "application/json"),
    ]
    dl_cols = st.columns(2)
    for idx, (fname, label, mime) in enumerate(downloads):
        fpath = OUTPUT_DIR / fname
        if fpath.exists():
            size_kb = fpath.stat().st_size / 1024.0
            with dl_cols[idx % 2]:
                st.download_button(
                    label=f"⬇️ {label} ({fname} · {size_kb:,.0f} KB)",
                    data=fpath.read_bytes(),
                    file_name=fname,
                    mime=mime,
                    width="stretch",
                )

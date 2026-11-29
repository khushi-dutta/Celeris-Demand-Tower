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


def render_view_3(ctx: dict) -> None:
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
    st.subheader("Demand Explorer — Hierarchy, Seasonality, Intermittency & Lifecycle")
    if tr_f.empty:
        st.info("No historical records match the current filter selection.")
    else:
        tot_unc = float(tr_f["Unconstrained_Demand"].sum())
        tot_rev = float(tr_f["Revenue_USD"].sum())
        n_skus = int(tr_f["SKU_ID"].nunique())
        zero_share = float((tr_f["Unconstrained_Demand"] == 0).mean() * 100.0)

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total Unconstrained Demand", f"{int(tot_unc):,}")
        k2.metric("Historical Revenue (USD)", f"${tot_rev/1e6:,.2f}M")
        k3.metric("Active SKUs", f"{n_skus:,}")
        k4.metric("Zero-Demand Month Share", f"{zero_share:.1f}%")

        r1c1, r1c2 = st.columns(2)
        with r1c1:
            fam_d = tr_f.groupby("Product_Family", as_index=False)["Unconstrained_Demand"].sum().sort_values("Unconstrained_Demand", ascending=True)
            fig_fd = px.bar(fam_d, x="Unconstrained_Demand", y="Product_Family", orientation="h", title="Historical Unconstrained Demand by Family", color_discrete_sequence=["#0ea5e9"])
            st.plotly_chart(style_plotly(fig_fd, height=340), width="stretch")
        with r1c2:
            reg_d = tr_f.groupby("Region", as_index=False)["Unconstrained_Demand"].sum().sort_values("Unconstrained_Demand", ascending=True)
            fig_rd = px.bar(reg_d, x="Unconstrained_Demand", y="Region", orientation="h", title="Historical Unconstrained Demand by Region", color_discrete_sequence=["#10b981"])
            st.plotly_chart(style_plotly(fig_rd, height=340), width="stretch")

        c1, c2 = st.columns(2)
        with c1:
            seas = tr_f.groupby(["Product_Family", "Month"], as_index=False)["Unconstrained_Demand"].mean()
            seas_piv = seas.pivot(index="Product_Family", columns="Month", values="Unconstrained_Demand")
            seas_norm = seas_piv.div(seas_piv.mean(axis=1), axis=0)
            fig_seas = px.imshow(seas_norm, text_auto=".2f", color_continuous_scale="RdYlBu_r", title="Seasonality Index (Mean = 1.0) by Family & Month")
            st.plotly_chart(style_plotly(fig_seas, height=400), width="stretch")
        with c2:
            int_f = apply_shared_filters(data["interm_enriched"], sel_fams, sel_skus, sel_regs, sel_chans, sel_custs)
            if not int_f.empty:
                fig_int = px.scatter(
                    int_f, x="ADI", y="CV2", color="Intermittency_Class",
                    hover_data=["SKU_ID", "Region", "Zero_Month_Pct"],
                    title="Syntetos-Boylan Intermittency Classification (ADI vs CV²)",
                    log_x=True,
                    color_discrete_sequence=["#0ea5e9", "#10b981", "#f59e0b", "#ef4444"],
                )
                st.plotly_chart(style_plotly(fig_int, height=400), width="stretch")

        st.markdown("#### Detailed SKU × Region × Customer Breakdown")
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
        st.dataframe(
            drill.sort_values("Total_Unconstrained", ascending=False).head(250),
            width="stretch",
            hide_index=True,
            column_config={
                "Total_Unconstrained": st.column_config.NumberColumn("Unconstrained Units", format="%,.0f"),
                "Total_Shipped": st.column_config.NumberColumn("Shipped Units", format="%,.0f"),
                "Total_Revenue": st.column_config.NumberColumn("Revenue (USD)", format="$%,.0f"),
                "Zero_Pct": st.column_config.NumberColumn("Zero-Demand %", format="%.1f%%"),
            },
        )



def render_view_4(ctx: dict) -> None:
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
    st.subheader("Anomaly Monitor — Errors vs Real Events & Behavioral Shifts")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Flagged Anomaly Records", f"{len(anom_f):,}")
    c2.metric("Data Errors Fixed", f"{int((anom_f['Category'] == 'Data Error').sum()) if not anom_f.empty else 0:,}")
    c3.metric("Supply Constraints", f"{int((anom_f['Category'] == 'Supply Constraint').sum()) if not anom_f.empty else 0:,}")
    c4.metric("Real Events / Outliers", f"{int(anom_f['Category'].isin(['Real Event', 'Real Event / Outlier']).sum()) if not anom_f.empty else 0:,}")

    # Plot aggregated time series with anomaly breakdown
    tot_ts = tr_f.groupby("Date", as_index=False).agg(Unconstrained=("Unconstrained_Demand", "sum"), Shipped=("Units_Sold_Imputed", "sum"))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=tot_ts["Date"], y=tot_ts["Shipped"], name="Shipped (Cleaned)", line=dict(color="#94a3b8", dash="dot")))
    fig.add_trace(go.Scatter(x=tot_ts["Date"], y=tot_ts["Unconstrained"], name="Unconstrained Demand", line=dict(color="#38bdf8", width=2.4)))
    if not anom_f.empty:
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
    style_plotly(fig, height=400, hovermode="x unified")
    fig.update_layout(title="Time Series with Flagged Anomalies & Stockout Reconstruction")
    st.plotly_chart(fig, width="stretch")

    if not anom_f.empty:
        ac1, ac2 = st.columns(2)
        with ac1:
            cat_cnt = anom_f.groupby("Category", as_index=False).size().rename(columns={"size": "Count"})
            fig_ac = px.pie(cat_cnt, names="Category", values="Count", hole=0.48, title="Anomaly Breakdown by Category", color_discrete_sequence=["#ef4444", "#f59e0b", "#0ea5e9", "#10b981"])
            st.plotly_chart(style_plotly(fig_ac, height=340), width="stretch")
        with ac2:
            typ_cnt = anom_f.groupby("Anomaly_Type", as_index=False).size().rename(columns={"size": "Count"}).sort_values("Count", ascending=True).tail(10)
            fig_at = px.bar(typ_cnt, x="Count", y="Anomaly_Type", orientation="h", title="Top 10 Anomaly Types Detected", color_discrete_sequence=["#f59e0b"])
            st.plotly_chart(style_plotly(fig_at, height=340), width="stretch")

    tab1, tab2 = st.tabs(["Anomaly Register", "Behavioral Shifts (Ordering Cycles, Customer Switches, Lost Accounts)"])
    with tab1:
        cat_sel = st.multiselect("Filter Anomaly Category", sorted(anom_f["Category"].unique()) if not anom_f.empty else [], default=[])
        show_anom = anom_f[anom_f["Category"].isin(cat_sel)] if cat_sel else anom_f
        st.dataframe(show_anom.head(500), width="stretch", hide_index=True)
    with tab2:
        beh_f = apply_shared_filters(data["beh_enriched"], sel_fams, sel_skus, sel_regs, sel_chans, sel_custs)
        st.dataframe(beh_f, width="stretch", hide_index=True)



def render_view_10(ctx: dict) -> None:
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
    st.subheader("Supply Constraints — Known Stockouts vs Inferred Unlisted Stockouts")
    st_f = apply_shared_filters(data["stock_enriched"], sel_fams, sel_skus, sel_regs, sel_chans, sel_custs)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Known Stockout Events", f"{int(tr_f['Is_Known_Stockout'].sum()):,}")
    c2.metric("Inferred Unlisted Stockouts", f"{int(tr_f['Is_Unlisted_Stockout'].sum()):,}")
    c3.metric("Reported Lost Units", f"{int(st_f['Lost_Units'].sum()):,}")
    c4.metric("Total Reconstructed Unmet Units", f"{int(tr_f['Estimated_Lost_Or_Unmet_Units'].sum()):,}")

    st.markdown("### Shipments vs. Reconstructed Demand — Real SKU Proof")
    st.caption(
        "Raw ERP shipment history (dotted gray) is distorted downward during stockouts and backorders. "
        "Shaded orange gaps show the unmet demand recovered by the reconstruction pipeline (green) across "
        "recorded stockout/backorder events (amber diamonds) and inferred unlisted stockouts (red crosses)."
    )
    sp_l, sp_r = st.columns(2)
    with sp_l:
        fig_sp1 = build_shipments_vs_reconstructed_chart(
            data["train"], data["stock"], "ELA-008", "Europe"
        )
        st.plotly_chart(fig_sp1, width="stretch")
    with sp_r:
        fig_sp2 = build_shipments_vs_reconstructed_chart(
            data["train"], data["stock"], "THM-068", "Asia Pacific"
        )
        st.plotly_chart(fig_sp2, width="stretch")

    with st.expander("Inspect Any Filtered SKU-Region Series"):
        sr_rank = (
            tr_f.groupby(["SKU_ID", "Region"], as_index=False)["Estimated_Lost_Or_Unmet_Units"]
            .sum()
            .sort_values("Estimated_Lost_Or_Unmet_Units", ascending=False)
        )
        if sr_rank.empty:
            st.info("No SKU-Region series match the current filters.")
        else:
            sr_opts = [f"{r['SKU_ID']} | {r['Region']} (+{int(r['Estimated_Lost_Or_Unmet_Units']):,}u)" for _, r in sr_rank.iterrows()]
            chosen = st.selectbox("Select SKU | Region (sorted by reconstructed unmet units)", sr_opts, index=0)
            c_sku, c_reg = chosen.split(" | ")[0], chosen.split(" | ")[1].rsplit(" (+", 1)[0]
            st.plotly_chart(
                build_shipments_vs_reconstructed_chart(data["train"], data["stock"], c_sku, c_reg),
                width="stretch",
            )

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        rsn = st_f.groupby("Reason", as_index=False)["Lost_Units"].sum().sort_values("Lost_Units", ascending=True)
        fig_rsn = px.bar(rsn, x="Lost_Units", y="Reason", orientation="h", title="Lost Units by Stockout Root Cause", color_discrete_sequence=["#ef4444"])
        st.plotly_chart(style_plotly(fig_rsn, height=370), width="stretch")
    with col_b:
        reg_unm = tr_f.groupby("Region", as_index=False)["Estimated_Lost_Or_Unmet_Units"].sum().sort_values("Estimated_Lost_Or_Unmet_Units", ascending=True)
        fig_reg_u = px.bar(reg_unm, x="Estimated_Lost_Or_Unmet_Units", y="Region", orientation="h", title="Reconstructed Unmet Units by Region", color_discrete_sequence=["#f59e0b"])
        st.plotly_chart(style_plotly(fig_reg_u, height=370), width="stretch")
    with col_c:
        unmet_m = tr_f.groupby("Date", as_index=False)["Estimated_Lost_Or_Unmet_Units"].sum()
        fig_unm = px.area(unmet_m, x="Date", y="Estimated_Lost_Or_Unmet_Units", title="Monthly Reconstructed Unmet Demand", color_discrete_sequence=["#f97316"])
        st.plotly_chart(style_plotly(fig_unm, height=370, hovermode="x unified"), width="stretch")


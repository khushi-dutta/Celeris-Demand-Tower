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


def render_view_1(ctx: dict) -> None:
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
    sub_rows = len(data["sub"])
    sub_nulls = int(data["sub"].isna().sum().sum())
    recon_diff = data["fc_sum"].get("hierarchy_reconciliation_max_diff", 0.0)
    st.markdown(
        f"""
        <div class="section-banner">
          <h2 style="margin:0; font-size:1.45rem; font-weight:700;">Celeris Automobili Industrial — Demand Forecasting & Planning Control Tower</h2>
          <p style="margin:0.25rem 0 0 0; color:#cbd5e1; font-size:0.9rem;">
            End-to-end cleaned history, unconstrained demand reconstruction, macro/event drivers, P10/P50/P90 forecasts, and reconciled S&OP planning.
          </p>
          <div class="pill-row">
            <span class="status-pill">Active Series: {active_series:,} / {total_series:,}</span>
            <span class="status-pill">Horizon: 19 Months (2026-11 → 2028-05)</span>
            <span class="status-pill">Hierarchy Recon Max Diff: {recon_diff}</span>
            <span class="status-pill status-pill-green">Forecast Plan Verified: {sub_rows:,} rows · {sub_nulls} nulls</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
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
    rho_val = float(data["fc_sum"].get("interval_calibration", {}).get("uncertainty_rho", 0.06))
    fc_m = _aggregate_correlated_intervals(fc_f, ["Date"], rho=rho_val).sort_values("Date")
    fc_tot_agg = _aggregate_correlated_intervals(fc_f, [], rho=rho_val)

    tot_19m_u = int(round(fc_tot_agg["P50"].iloc[0])) if not fc_tot_agg.empty else 0
    tot_19m_p10 = int(round(fc_tot_agg["P10"].iloc[0])) if not fc_tot_agg.empty else 0
    tot_19m_p90 = int(round(fc_tot_agg["P90"].iloc[0])) if not fc_tot_agg.empty else 0
    tot_19m_rev = float(fc_tot_agg["Rev_P50"].iloc[0]) if not fc_tot_agg.empty else 0.0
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
    style_plotly(fig, height=430, hovermode="x unified")
    fig.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
    st.plotly_chart(fig, width="stretch")

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        fam_mix = fc_f.groupby("Product_Family", as_index=False)["P50_Forecast"].sum().sort_values("P50_Forecast", ascending=True)
        fig_fam = px.bar(fam_mix, x="P50_Forecast", y="Product_Family", orientation="h", title="19M Forecast Mix by Family", color_discrete_sequence=["#0ea5e9"])
        st.plotly_chart(style_plotly(fig_fam, height=340), width="stretch")
    with col_b:
        reg_mix = fc_f.groupby("Region", as_index=False)["P50_Forecast"].sum().sort_values("P50_Forecast", ascending=True)
        fig_reg = px.bar(reg_mix, x="P50_Forecast", y="Region", orientation="h", title="19M Forecast Mix by Region", color_discrete_sequence=["#10b981"])
        st.plotly_chart(style_plotly(fig_reg, height=340), width="stretch")
    with col_c:
        ch_mix = fc_f.groupby("Sales_Channel", as_index=False)["P50_Forecast"].sum()
        fig_ch = px.pie(ch_mix, names="Sales_Channel", values="P50_Forecast", hole=0.48, title="19M Forecast Mix by Channel", color_discrete_sequence=["#38bdf8", "#10b981", "#f59e0b", "#a855f7"])
        st.plotly_chart(style_plotly(fig_ch, height=340), width="stretch")

    if not fc_f.empty:
        # Row 3: Family x Region Heatmap + Quarterly P10/P50/P90 S&OP View
        ex_r3_l, ex_r3_r = st.columns(2)
        with ex_r3_l:
            fr_piv = fc_f.pivot_table(
                index="Product_Family",
                columns="Region",
                values="P50_Forecast",
                aggfunc="sum",
                fill_value=0,
            )
            fig_hm = px.imshow(
                fr_piv,
                text_auto=",",
                color_continuous_scale="Tealgrn",
                title="19M P50 Demand Matrix (Product Family × Region)",
            )
            st.plotly_chart(style_plotly(fig_hm, height=370), width="stretch")
        with ex_r3_r:
            q_df = fc_f[["Date", "P10_Forecast", "P50_Forecast", "P90_Forecast"]].copy()
            q_dt = pd.to_datetime(q_df["Date"] + "-01")
            q_df["Quarter"] = q_dt.dt.to_period("Q").astype(str)
            q_agg = q_df.groupby("Quarter", as_index=False)[["P10_Forecast", "P50_Forecast", "P90_Forecast"]].sum().sort_values("Quarter")
            fig_q = px.bar(
                q_agg,
                x="Quarter",
                y=["P10_Forecast", "P50_Forecast", "P90_Forecast"],
                barmode="group",
                title="Quarterly S&OP Forecast Bands (P10 / P50 / P90 Units)",
                color_discrete_map={"P10_Forecast": "#64748b", "P50_Forecast": "#10b981", "P90_Forecast": "#0ea5e9"},
            )
            st.plotly_chart(style_plotly(fig_q, height=370, hovermode="x unified"), width="stretch")

        # Row 4: Top 10 SKUs by Revenue + Top Customers & Powertrain Split
        ex_r4_l, ex_r4_r, ex_r4_pt = st.columns([1.2, 1.1, 0.9])
        with ex_r4_l:
            top_skus = (
                fc_f.groupby(["SKU_ID", "Powertrain_Application"], as_index=False)["Revenue_P50_USD"]
                .sum()
                .sort_values("Revenue_P50_USD", ascending=False)
                .head(10)
                .sort_values("Revenue_P50_USD", ascending=True)
            )
            fig_tsku = px.bar(
                top_skus,
                x="Revenue_P50_USD",
                y="SKU_ID",
                color="Powertrain_Application",
                orientation="h",
                title="Top 10 SKUs by 19M Forecast Revenue (USD)",
                color_discrete_map={"EV": "#10b981", "ICE": "#ef4444", "Universal": "#38bdf8"},
            )
            st.plotly_chart(style_plotly(fig_tsku, height=360), width="stretch")
        with ex_r4_r:
            top_cust = (
                fc_f.groupby("Customer_Name", as_index=False)["P50_Forecast"]
                .sum()
                .sort_values("P50_Forecast", ascending=False)
                .head(8)
                .sort_values("P50_Forecast", ascending=True)
            )
            fig_tcust = px.bar(
                top_cust,
                x="P50_Forecast",
                y="Customer_Name",
                orientation="h",
                title="Top 8 Customer Accounts (19M P50 Units)",
                color_discrete_sequence=["#a855f7"],
            )
            st.plotly_chart(style_plotly(fig_tcust, height=360), width="stretch")
        with ex_r4_pt:
            pt_mix = fc_f.groupby("Powertrain_Application", as_index=False)["P50_Forecast"].sum()
            fig_pt = px.pie(
                pt_mix,
                names="Powertrain_Application",
                values="P50_Forecast",
                hole=0.5,
                title="19M Mix by Powertrain",
                color="Powertrain_Application",
                color_discrete_map={"EV": "#10b981", "ICE": "#ef4444", "Universal": "#38bdf8"},
            )
            st.plotly_chart(style_plotly(fig_pt, height=360), width="stretch")

    if not fc_f.empty and not tr_f.empty:
        top_fam_row = fc_f.groupby("Product_Family", as_index=False)["P50_Forecast"].sum().sort_values("P50_Forecast", ascending=False).iloc[0]
        top_reg_row = fc_f.groupby("Region", as_index=False)["P50_Forecast"].sum().sort_values("P50_Forecast", ascending=False).iloc[0]
        unmet_tot = int(tr_f["Estimated_Lost_Or_Unmet_Units"].sum())
        shipped_tot = max(int(tr_f["Units_Sold_Imputed"].sum()), 1)
        uplift_pct = unmet_tot / shipped_tot * 100.0
        ic1, ic2, ic3 = st.columns(3)
        ic1.markdown(
            f'<div class="insight-card"><h4>Top Forecast Family</h4><p><b>{top_fam_row["Product_Family"]}</b> leads the 19-month horizon with <b>{int(top_fam_row["P50_Forecast"]):,}</b> P50 units.</p></div>',
            unsafe_allow_html=True,
        )
        ic2.markdown(
            f'<div class="insight-card" style="border-left-color:#38bdf8;"><h4>Leading Demand Region</h4><p><b>{top_reg_row["Region"]}</b> accounts for <b>{int(top_reg_row["P50_Forecast"]):,}</b> P50 units ({top_reg_row["P50_Forecast"]/max(tot_19m_u,1)*100:.1f}% share).</p></div>',
            unsafe_allow_html=True,
        )
        ic3.markdown(
            f'<div class="insight-card" style="border-left-color:#f59e0b;"><h4>Unconstrained Demand Recovery</h4><p>Stockout reconstruction recovered <b>{unmet_tot:,}</b> unmet units (<b>+{uplift_pct:.1f}%</b> over shipped history).</p></div>',
            unsafe_allow_html=True,
        )



def render_view_2(ctx: dict) -> None:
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
        fig_dq = px.bar(
            issue_df.sort_values("Rows_Affected"),
            x="Rows_Affected",
            y="Issue_Type",
            color="File",
            orientation="h",
            title="Data Quality Issues Detected & Resolved (Cell/Check Counts)",
            color_discrete_sequence=["#0ea5e9", "#10b981"],
        )
        st.plotly_chart(style_plotly(fig_dq, height=470), width="stretch")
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
        st.markdown("#### Before vs After Cleaning Scorecard")
        st.dataframe(
            comp_df,
            width="stretch",
            hide_index=True,
            column_config={
                "Before": st.column_config.NumberColumn("Before", format="%,d"),
                "After": st.column_config.NumberColumn("After", format="%,d"),
            },
        )
    st.dataframe(
        issue_df,
        width="stretch",
        hide_index=True,
        column_config={"Rows_Affected": st.column_config.NumberColumn("Rows Affected", format="%,d")},
    )


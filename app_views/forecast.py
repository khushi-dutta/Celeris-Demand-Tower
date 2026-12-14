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


def render_view_5(ctx: dict) -> None:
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

        st.dataframe(
            m_df.sort_values("WAPE_Pct"),
            width="stretch",
            hide_index=True,
            column_config={
                "WAPE_Pct": st.column_config.NumberColumn("WAPE (%)", format="%.2f%%"),
                "Bias_Pct": st.column_config.NumberColumn("Bias (%)", format="%+.2f%%"),
                "Fold1_WAPE": st.column_config.NumberColumn("Fold 1 WAPE", format="%.2f%%"),
                "Fold1_Bias": st.column_config.NumberColumn("Fold 1 Bias", format="%+.2f%%"),
                "Fold2_WAPE": st.column_config.NumberColumn("Fold 2 WAPE", format="%.2f%%"),
                "Fold2_Bias": st.column_config.NumberColumn("Fold 2 Bias", format="%+.2f%%"),
            },
        )

        eval_col = "Pred_Final_Pipeline" if "Pred_Final_Pipeline" in bt_f.columns else "Pred_ML"
        if "Target_Type" in bt_f.columns:
            st.markdown("#### Accuracy by Target Provenance (Observed vs Known Stockout vs Reconstructed)")
            tt_rows = []
            for tt, g in bt_f.groupby("Target_Type"):
                wt, bt_v = compute_wape_bias(g["Actual"].values, g[eval_col].values)
                tt_rows.append({"Target_Type": tt, "Rows": len(g), "WAPE_Pct": round(wt, 2), "Bias_Pct": round(bt_v, 2)})
            st.dataframe(
                pd.DataFrame(tt_rows),
                width="stretch",
                hide_index=True,
                column_config={
                    "Rows": st.column_config.NumberColumn("Rows", format="%,d"),
                    "WAPE_Pct": st.column_config.NumberColumn("WAPE (%)", format="%.2f%%"),
                    "Bias_Pct": st.column_config.NumberColumn("Bias (%)", format="%+.2f%%"),
                },
            )

        col_a, col_b = st.columns(2)
        with col_a:
            fig_wape = px.bar(
                m_df.sort_values("WAPE_Pct"),
                x="Model",
                y="WAPE_Pct",
                text="WAPE_Pct",
                title="19-Month Rolling Backtest WAPE (%) by Model",
                color="WAPE_Pct",
                color_continuous_scale="Tealgrn",
            )
            fig_wape.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
            st.plotly_chart(style_plotly(fig_wape, height=380), width="stretch")
        with col_b:
            h_rows = []
            for h, g in bt_f.groupby("Horizon"):
                w_ml, b_ml = compute_wape_bias(g["Actual"].values, g[eval_col].values)
                w_sn, _ = compute_wape_bias(g["Actual"].values, g["Pred_Seasonal_Naive"].values)
                h_rows.append({"Horizon": int(h), "Final_Pipeline_WAPE": w_ml, "SeasonalNaive_WAPE": w_sn, "Final_Pipeline_Bias": b_ml})
            h_df = pd.DataFrame(h_rows).sort_values("Horizon")
            fig_h = px.line(
                h_df,
                x="Horizon",
                y=["Final_Pipeline_WAPE", "SeasonalNaive_WAPE"],
                markers=True,
                title="WAPE (%) by Forecast Horizon (Months 1–19)",
                color_discrete_map={"Final_Pipeline_WAPE": "#10b981", "SeasonalNaive_WAPE": "#64748b"},
            )
            st.plotly_chart(style_plotly(fig_h, height=380, hovermode="x unified"), width="stretch")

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
    bt_fold2 = bt_f[bt_f["Fold"] == 2].groupby("Date", as_index=False)[eval_col].sum() if not bt_f.empty else pd.DataFrame()
    rho_val = float(data["fc_sum"].get("interval_calibration", {}).get("uncertainty_rho", 0.06))
    fc_tot = _aggregate_correlated_intervals(fc_f, ["Date"], rho=rho_val).sort_values("Date")
    fig_fc = go.Figure()
    fig_fc.add_trace(go.Scatter(x=hist_tot["Date"], y=hist_tot["Unconstrained_Demand"], name="Actual Unconstrained", line=dict(color="#38bdf8", width=2.2)))
    if not bt_fold2.empty:
        fig_fc.add_trace(go.Scatter(x=bt_fold2["Date"], y=bt_fold2[eval_col], name="Fold-2 Backtest Pred (2025-04→2026-10)", line=dict(color="#f97316", dash="dot", width=2)))
    fig_fc.add_trace(go.Scatter(x=fc_tot["Date"], y=fc_tot["P90"], line=dict(width=0), showlegend=False))
    fig_fc.add_trace(go.Scatter(x=fc_tot["Date"], y=fc_tot["P10"], name=f"Correlated P10–P90 (ρ={rho_val:.3f})", fill="tonexty", fillcolor="rgba(16,185,129,0.2)", line=dict(width=0)))
    fig_fc.add_trace(go.Scatter(x=fc_tot["Date"], y=fc_tot["P50"], name="Forecast P50", line=dict(color="#10b981", width=3)))
    add_forecast_divider(fig_fc)
    style_plotly(fig_fc, height=410, hovermode="x unified")
    fig_fc.update_layout(title="Actuals vs Backtest vs Future Forecast (P10/P50/P90)")
    st.plotly_chart(fig_fc, width="stretch")

    if not data["imp"].empty:
        top_imp = data["imp"].sort_values("Importance_Mean", ascending=True).tail(15)
        fig_imp = px.bar(
            top_imp,
            x="Importance_Mean",
            y="Feature",
            orientation="h",
            title="Top 15 Demand Drivers (LightGBM Mean Feature Importance)",
            color_discrete_sequence=["#38bdf8"],
        )
        st.plotly_chart(style_plotly(fig_imp, height=400), width="stretch")

    drv_df = data.get("drivers", pd.DataFrame())
    if not drv_df.empty and not fc_f.empty:
        st.markdown("#### Per-SKU TreeSHAP Forecast Driver Waterfall (`pred_contrib`)")
        drv_f = drv_df.merge(fc_f[["Date", "SKU_ID", "Region"]].drop_duplicates(), on=["Date", "SKU_ID", "Region"], how="inner")
        if not drv_f.empty:
            sr_opts = sorted((drv_f["SKU_ID"] + " | " + drv_f["Region"]).unique())
            sel_sr = st.selectbox("Inspect Series TreeSHAP Attribution", sr_opts, index=0)
            s_id, r_id = sel_sr.split(" | ", 1)
            sub_d = drv_f[(drv_f["SKU_ID"] == s_id) & (drv_f["Region"] == r_id)].sort_values("Date")
            pillars = ["Order_Level_Trend", "Seasonality_Cycle", "Macro_Drivers", "Events_Pricing", "Product_Lifecycle"]
            mean_base = float(sub_d["Base_Units"].mean())
            mean_vals = [float(sub_d[p].mean()) for p in pillars]
            mean_total = mean_base + sum(mean_vals)
            fig_wf = go.Figure(
                go.Waterfall(
                    orientation="v",
                    measure=["absolute"] + ["relative"] * len(pillars) + ["total"],
                    x=["Base Prior"] + [p.replace("_", " ") for p in pillars] + ["Mean L1 Forecast"],
                    y=[mean_base] + mean_vals + [mean_total],
                    connector=dict(line=dict(color="rgba(148,163,184,0.4)")),
                    increasing=dict(marker=dict(color="#10b981")),
                    decreasing=dict(marker=dict(color="#f97316")),
                    totals=dict(marker=dict(color="#38bdf8")),
                )
            )
            st.plotly_chart(style_plotly(fig_wf, height=360), width="stretch")
            top_p = max(zip(pillars, mean_vals), key=lambda kv: abs(kv[1]))
            st.caption(
                f"Average monthly L1 forecast for **{s_id} ({r_id})** is **{mean_total:,.1f} units** "
                f"(base prior {mean_base:,.1f}u), with the largest net push from **{top_p[0].replace('_', ' ')}** ({top_p[1]:+,.1f}u)."
            )



def render_view_6(ctx: dict) -> None:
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
    st.subheader("Macroeconomic Lead/Lag Structure, Temporal Stability & EV Transition")
    ll_df = data["ll"]
    stab_df = data["stab"]

    c1, c2 = st.columns(2)
    with c1:
        fam_sel = st.selectbox("Select Product Family for Lag Profile", sorted(ll_df["Product_Family"].unique()))
        sub_ll = ll_df[ll_df["Product_Family"] == fam_sel].pivot(index="Indicator", columns="Lag_Months", values="Level_Corr")
        fig_ll = px.imshow(sub_ll, text_auto=".2f", color_continuous_scale="RdBu", zmin=-1, zmax=1, title=f"Lead/Lag Correlation Heatmap — {fam_sel}")
        st.plotly_chart(style_plotly(fig_ll, height=380), width="stretch")
    with c2:
        best_lag_piv = stab_df.pivot(index="Product_Family", columns="Indicator", values="Overall_Best_Lag")
        fig_bl = px.imshow(best_lag_piv, text_auto=True, color_continuous_scale="Viridis", title="Optimal Macro Lead Time (Months) by Family & Indicator")
        st.plotly_chart(style_plotly(fig_bl, height=380), width="stretch")

    st.markdown("#### Temporal Stability of Lag Structure (2019–2022 vs 2023–2026)")
    st.dataframe(stab_df, width="stretch", hide_index=True)

    # EV vs ICE Structural Shift
    pt_df = pd.DataFrame(data["ev_sum"]["powertrain_monthly_totals"])
    fig_ev = px.line(
        pt_df,
        x="Date",
        y=[c for c in ["EV", "ICE", "Universal"] if c in pt_df.columns],
        title="Structural Powertrain Transition: EV Surge vs ICE Decline",
        color_discrete_map={"EV": "#10b981", "ICE": "#ef4444", "Universal": "#38bdf8"},
    )
    st.plotly_chart(style_plotly(fig_ev, height=380, hovermode="x unified"), width="stretch")



def render_view_7(ctx: dict) -> None:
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
    st.subheader("What-If Scenario Simulator — Illustrative Macro & Price Sensitivity")
    st.info(
        "Adjust macro and pricing levers below (or pick a quick preset) to simulate signed elasticity impacts around the baseline P50 forecast."
    )

    def _apply_preset(pmi: float, orders: float, ev: float, price: float) -> None:
        st.session_state["sim_pmi"] = pmi
        st.session_state["sim_orders"] = orders
        st.session_state["sim_ev"] = ev
        st.session_state["sim_price"] = price

    p1, p2, p3, p4 = st.columns(4)
    p1.button("Reset Baseline", on_click=_apply_preset, args=(0.0, 0.0, 0.0, 0.0), width="stretch")
    p2.button("Macro Recession", on_click=_apply_preset, args=(-5.0, -10.0, 0.0, 2.0), width="stretch")
    p3.button("EV Adoption Boom", on_click=_apply_preset, args=(2.0, 5.0, 10.0, -1.0), width="stretch")
    p4.button("Price Inflation Shock", on_click=_apply_preset, args=(-1.5, -4.0, 2.0, 6.0), width="stretch")

    c1, c2, c3, c4 = st.columns(4)
    pmi_delta = c1.slider("ISM Manufacturing PMI (Δ pts)", -8.0, 8.0, -3.0, 0.5, key="sim_pmi")
    orders_delta = c2.slider("New Vehicle Orders Index (Δ pts)", -15.0, 15.0, 0.0, 1.0, key="sim_orders")
    ev_delta = c3.slider("EV Adoption Index (Δ pts)", -10.0, 15.0, 0.0, 1.0, key="sim_ev")
    price_delta = c4.slider("Extra Price Hike / Surcharge (%)", -5.0, 10.0, 0.0, 0.5, key="sim_price")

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
        # The sign must come first: st.metric only shows a red down arrow when the delta text starts with "-".
        rev_delta_m = round((scen_r - base_r) / 1e6, 2)
        rev_sign = "-" if rev_delta_m < 0 else "+"
        m3.metric("Scenario 19M Revenue", f"${scen_r/1e6:,.2f}M", f"{rev_sign}${abs(rev_delta_m):,.2f}M")

        comp_m = sim_df.groupby("Date", as_index=False)[["P50_Forecast", "Scenario_Units"]].sum()
        fam_sim = sim_df.groupby("Product_Family", as_index=False)[["P50_Forecast", "Scenario_Units"]].sum()
        sc_l, sc_r = st.columns([1.25, 1])
        with sc_l:
            fig_s = px.line(
                comp_m,
                x="Date",
                y=["P50_Forecast", "Scenario_Units"],
                markers=True,
                title="Baseline P50 vs What-If Scenario Monthly Trajectory",
                color_discrete_map={"P50_Forecast": "#64748b", "Scenario_Units": "#10b981"},
            )
            st.plotly_chart(style_plotly(fig_s, height=390, hovermode="x unified"), width="stretch")
        with sc_r:
            fig_sf = px.bar(
                fam_sim,
                x="Product_Family",
                y=["P50_Forecast", "Scenario_Units"],
                barmode="group",
                title="Scenario Impact by Product Family (19M Units)",
                color_discrete_map={"P50_Forecast": "#64748b", "Scenario_Units": "#0ea5e9"},
            )
            st.plotly_chart(style_plotly(fig_sf, height=390), width="stretch")


"""Shared plotting, filtering, and aggregation helpers for Control Tower views."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs"

def style_plotly(fig: go.Figure, height: int | None = None, hovermode: str | None = None) -> go.Figure:
    """Apply consistent dark-slate executive styling to all Plotly figures."""
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15, 23, 42, 0.45)",
        font=dict(color="#e2e8f0", family="Inter, system-ui, sans-serif", size=12),
        title=dict(font=dict(size=15, color="#f8fafc"), x=0.01, y=0.96),
        legend=dict(
            bgcolor="rgba(15, 23, 42, 0.7)",
            bordercolor="rgba(148, 163, 184, 0.22)",
            borderwidth=1,
        ),
        margin=dict(l=14, r=14, t=54, b=14),
    )
    fig.update_xaxes(gridcolor="rgba(148, 163, 184, 0.12)", zerolinecolor="rgba(148, 163, 184, 0.2)")
    fig.update_yaxes(gridcolor="rgba(148, 163, 184, 0.12)", zerolinecolor="rgba(148, 163, 184, 0.2)")
    if height is not None:
        fig.update_layout(height=height)
    if hovermode is not None:
        fig.update_layout(hovermode=hovermode)
    return fig


def build_shipments_vs_reconstructed_chart(
    train_df: pd.DataFrame,
    stock_df: pd.DataFrame,
    sku_id: str,
    region: str,
) -> go.Figure:
    """Plot raw ERP shipments vs. unconstrained reconstructed demand for a single SKU-Region."""
    sub = train_df[(train_df["SKU_ID"] == sku_id) & (train_df["Region"] == region)].copy()
    if sub.empty:
        return style_plotly(go.Figure().update_layout(title=f"{sku_id} ({region}) — No data"), height=400)

    sub = sub.sort_values("Date").merge(
        stock_df[["Date", "SKU_ID", "Region", "Backordered_Units", "Lost_Units", "Reason", "Stockout_Days"]],
        on=["Date", "SKU_ID", "Region"],
        how="left",
    )
    shipped = float(sub["Units_Sold_Imputed"].sum())
    reconstructed = float(sub["Unconstrained_Demand"].sum())
    unmet = float(sub["Estimated_Lost_Or_Unmet_Units"].sum())
    uplift_pct = (unmet / max(shipped, 1.0)) * 100.0
    known_n = int(sub["Is_Known_Stockout"].sum())
    unlisted_n = int(sub["Is_Unlisted_Stockout"].sum())

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=sub["Date"],
            y=sub["Units_Sold_Imputed"],
            name="Raw ERP Shipments",
            line=dict(color="#94a3b8", width=2, dash="dot"),
            hovertemplate="Date: %{x}<br>ERP Shipped: %{y:,.0f} units<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=sub["Date"],
            y=sub["Unconstrained_Demand"],
            name="Reconstructed Demand",
            fill="tonexty",
            fillcolor="rgba(249, 115, 22, 0.22)",
            line=dict(color="#10b981", width=2.6),
            hovertemplate="Date: %{x}<br>Reconstructed Demand: %{y:,.0f} units<extra></extra>",
        )
    )

    known_pts = sub[sub["Is_Known_Stockout"] == True]
    if not known_pts.empty:
        hover_known = [
            (
                f"<b>Known Stockout</b> ({r['Date']})<br>"
                f"Reason: {r['Reason'] if pd.notna(r['Reason']) else 'Recorded stockout'}<br>"
                f"ERP Shipped: {int(r['Units_Sold_Imputed']):,}<br>"
                f"Reconstructed: {int(r['Unconstrained_Demand']):,}<br>"
                f"Backordered: {int(r['Backordered_Units']) if pd.notna(r['Backordered_Units']) else 0:,} | "
                f"Lost: {int(r['Lost_Units']) if pd.notna(r['Lost_Units']) else 0:,}"
            )
            for _, r in known_pts.iterrows()
        ]
        fig.add_trace(
            go.Scatter(
                x=known_pts["Date"],
                y=known_pts["Unconstrained_Demand"],
                mode="markers",
                name=f"Known Stockout / Backorder ({known_n})",
                marker=dict(symbol="diamond", size=9, color="#f59e0b", line=dict(color="#0f172a", width=1)),
                text=hover_known,
                hovertemplate="%{text}<extra></extra>",
            )
        )

    unlisted_pts = sub[sub["Is_Unlisted_Stockout"] == True]
    if not unlisted_pts.empty:
        hover_unl = [
            (
                f"<b>Inferred Unlisted Stockout</b> ({r['Date']})<br>"
                f"ERP Shipped: {int(r['Units_Sold_Imputed']):,}<br>"
                f"Reconstructed: {int(r['Unconstrained_Demand']):,}<br>"
                f"Recovered Unmet: +{int(r['Estimated_Lost_Or_Unmet_Units']):,} units"
            )
            for _, r in unlisted_pts.iterrows()
        ]
        fig.add_trace(
            go.Scatter(
                x=unlisted_pts["Date"],
                y=unlisted_pts["Unconstrained_Demand"],
                mode="markers",
                name=f"Inferred Unlisted Stockout ({unlisted_n})",
                marker=dict(symbol="x", size=9, color="#ef4444", line=dict(color="#fca5a5", width=1)),
                text=hover_unl,
                hovertemplate="%{text}<extra></extra>",
            )
        )

    peak_idx = sub["Estimated_Lost_Or_Unmet_Units"].idxmax()
    peak_row = sub.loc[peak_idx]
    if peak_row["Estimated_Lost_Or_Unmet_Units"] > 0:
        peak_tag = (
            str(peak_row["Reason"])
            if pd.notna(peak_row["Reason"])
            else ("Unlisted stockout" if bool(peak_row["Is_Unlisted_Stockout"]) else "Unmet gap")
        )
        fig.add_annotation(
            x=peak_row["Date"],
            y=float(peak_row["Unconstrained_Demand"]),
            text=f"+{int(peak_row['Estimated_Lost_Or_Unmet_Units']):,}u ({peak_tag})",
            showarrow=True,
            arrowhead=2,
            arrowcolor="#f97316",
            ax=0,
            ay=-34,
            bgcolor="rgba(15, 23, 42, 0.88)",
            bordercolor="#f97316",
            borderwidth=1,
            font=dict(color="#fdba74", size=11),
        )

    fig.update_layout(
        title=(
            f"<b>{sku_id} ({region})</b><br>"
            f"<span style='font-size:12px'>Shipments ({int(shipped):,}) vs. "
            f"Reconstructed ({int(reconstructed):,}) · +{int(unmet):,}u (+{uplift_pct:.1f}%)</span>"
        ),
        legend=dict(orientation="h", yanchor="top", y=-0.12, xanchor="left", x=0),
    )
    fig.update_yaxes(title_text="Monthly Units")
    # Legend sits below the plot so it never covers the two-line title.
    return style_plotly(fig, height=470, hovermode="x unified").update_layout(margin_t=68)


def _aggregate_correlated_intervals(
    df: pd.DataFrame,
    group_cols: list[str],
    rho: float = 0.06,
) -> pd.DataFrame:
    """Aggregate P10/P50/P90 with cross-series error correlation rho (exact for N=1 and calibrated for portfolios)."""
    if df.empty:
        return pd.DataFrame(columns=group_cols + ["P10", "P50", "P90", "Rev_P10", "Rev_P50", "Rev_P90"])
    work = df.copy()
    z = 1.28155
    work["_sl"] = np.maximum(work["P50_Forecast"] - work["P10_Forecast"], 0.0) / z
    work["_su"] = np.maximum(work["P90_Forecast"] - work["P50_Forecast"], 0.0) / z
    work["_sl2"] = work["_sl"] ** 2
    work["_su2"] = work["_su"] ** 2
    work["_rsl"] = np.maximum(work["Revenue_P50_USD"] - work["Revenue_P10_USD"], 0.0) / z
    work["_rsu"] = np.maximum(work["Revenue_P90_USD"] - work["Revenue_P50_USD"], 0.0) / z
    work["_rsl2"] = work["_rsl"] ** 2
    work["_rsu2"] = work["_rsu"] ** 2

    if group_cols:
        agg = work.groupby(group_cols, as_index=False)[
            ["P50_Forecast", "Revenue_P50_USD", "_sl", "_su", "_sl2", "_su2", "_rsl", "_rsu", "_rsl2", "_rsu2"]
        ].sum()
    else:
        agg = pd.DataFrame(
            [work[["P50_Forecast", "Revenue_P50_USD", "_sl", "_su", "_sl2", "_su2", "_rsl", "_rsu", "_rsl2", "_rsu2"]].sum()]
        )

    def _band(s_sum: np.ndarray, s2_sum: np.ndarray) -> np.ndarray:
        var = (1.0 - rho) * s2_sum + rho * (s_sum ** 2)
        return z * np.sqrt(np.maximum(var, 0.0))

    p50 = agg["P50_Forecast"].values.astype(float)
    rp50 = agg["Revenue_P50_USD"].values.astype(float)
    agg["P50"] = p50
    agg["P10"] = np.maximum(0.0, p50 - _band(agg["_sl"].values, agg["_sl2"].values))
    agg["P90"] = p50 + _band(agg["_su"].values, agg["_su2"].values)
    agg["Rev_P50"] = rp50
    agg["Rev_P10"] = np.maximum(0.0, rp50 - _band(agg["_rsl"].values, agg["_rsl2"].values))
    agg["Rev_P90"] = rp50 + _band(agg["_rsu"].values, agg["_rsu2"].values)
    return agg[group_cols + ["P10", "P50", "P90", "Rev_P10", "Rev_P50", "Rev_P90"]]


def apply_shared_filters(
    df: pd.DataFrame,
    fams: list[str],
    skus: list[str],
    regs: list[str],
    chans: list[str],
    custs: list[str],
) -> pd.DataFrame:
    if not (fams or skus or regs or chans or custs):
        return df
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

"""Post-processing: cold-start replacements, event multipliers, Ridge targets, and integer hierarchy reconciliation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from .config import MACRO_FEATURES, TRAIN_END
from .utils import month_diff

def compute_wape_and_bias(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    """Compute WAPE (%) and Bias (%) safely."""
    denom = float(np.sum(np.abs(y_true)))
    if denom <= 0:
        return 0.0, 0.0
    wape = float(np.sum(np.abs(y_true - y_pred)) / denom * 100.0)
    bias = float(np.sum(y_pred - y_true) / denom * 100.0)
    return round(wape, 3), round(bias, 3)


def compute_pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, q: float) -> float:
    """Compute mean pinball (quantile) loss for quantile q in (0, 1)."""
    diff = y_true - y_pred
    loss = np.maximum(q * diff, (q - 1.0) * diff)
    return round(float(np.mean(loss)), 4) if len(loss) > 0 else 0.0


def _estimate_orion_shutdown_multiplier(train_enriched: pd.DataFrame) -> float:
    """Estimate customer plant shutdown multiplier from comparable historical EV-038 (Nexon strike)."""
    nexon = train_enriched[
        (train_enriched["Customer_Name"] == "Nexon Motor Group")
        & (train_enriched["Region"] == "Europe")
    ].copy()
    if nexon.empty:
        return 0.45
    strike_mean = nexon.loc[nexon["Date"].between("2023-10", "2023-11"), "Unconstrained_Demand"].mean()
    pre_mean = nexon.loc[nexon["Date"].between("2023-04", "2023-09"), "Unconstrained_Demand"].mean()
    if pd.isna(strike_mean) or pd.isna(pre_mean) or pre_mean <= 0:
        return 0.45
    return round(float(np.clip(strike_mean / pre_mean, 0.25, 0.75)), 3)


def _estimate_replacement_curves(
    train_enriched: pd.DataFrame,
    sku_df: pd.DataFrame,
    cutoff_date: str | None = None,
) -> dict[str, Any]:
    """Learn empirical new-SKU ramp-up curves strictly from replacement pairs <= cutoff_date."""
    hist = train_enriched if cutoff_date is None else train_enriched[train_enriched["Date"] <= cutoff_date]
    repl_rows = sku_df[sku_df["Replaces_SKU"].notna()].copy()
    if cutoff_date is not None:
        repl_rows = repl_rows[repl_rows["Launch_Date"] <= cutoff_date]
    else:
        repl_rows = repl_rows[repl_rows["Lifecycle_Status"] == "Active"]

    ramp_ratios: dict[int, list[float]] = {0: [], 1: [], 2: [], 3: [], 4: [], 5: []}
    pairs_used: list[str] = []

    for r in repl_rows.itertuples(index=False):
        new_sku = r.SKU_ID
        old_sku = r.Replaces_SKU
        launch = r.Launch_Date
        old_hist = hist[(hist["SKU_ID"] == old_sku) & (hist["Date"] < launch)]
        if old_hist.empty:
            continue
        old_base_dict, _ = _estimate_predecessor_baseline(old_hist)
        old_base = pd.Series(old_base_dict)
        new_hist = hist[(hist["SKU_ID"] == new_sku) & (hist["Date"] >= launch)].copy()
        if new_hist.empty:
            continue
        pairs_used.append(f"{old_sku}->{new_sku}")
        new_hist["m_since"] = [month_diff(d, launch) for d in new_hist["Date"]]
        for m_s in range(6):
            sub = new_hist[new_hist["m_since"] == m_s]
            if not sub.empty:
                tot_new = float(sub["Unconstrained_Demand"].sum())
                # Compare only over regions where both old & new exist
                common_regs = set(sub["Region"].unique()) & set(old_base.index)
                tot_old_base = float(old_base.loc[list(common_regs)].sum()) if common_regs else 0.0
                if tot_old_base > 0:
                    ramp_ratios[m_s].append(tot_new / tot_old_base)

    curve = {
        m_s: round(min(1.05, float(np.median(vals)) if vals else min(1.0, 0.25 + 0.20 * m_s)), 3)
        for m_s, vals in ramp_ratios.items()
    }
    prev = 0.15
    for m_s in range(6):
        curve[m_s] = min(1.05, max(prev, curve[m_s]))
        prev = curve[m_s]
    return {"ramp_by_month_since_launch": curve, "pairs_used": pairs_used}


def _estimate_predecessor_baseline(old_hist: pd.DataFrame) -> tuple[dict[str, float], dict[int, float]]:
    """Estimate 12m predecessor regional baseline excluding trailing EOL ramp-down."""
    if old_hist.empty:
        return {}, {}
    # Use last 12 months; if the final 3 months dropped < 50% of the prior 9m mean (EOL ramp-down), exclude them
    old_sorted = old_hist.sort_values("Date")
    reg_base: dict[str, float] = {}
    for reg, g in old_sorted.groupby("Region"):
        u = g["Unconstrained_Demand"].values.astype(float)
        u12 = u[-12:] if len(u) >= 12 else u
        if len(u12) >= 6:
            prior_m = float(np.mean(u12[:-3]))
            tail_m = float(np.mean(u12[-3:]))
            if prior_m > 0 and tail_m < 0.5 * prior_m:
                u12 = u12[:-3]
        reg_base[reg] = float(np.mean(u12)) if len(u12) > 0 else 0.0
    old_seas = old_sorted.groupby("Month")["Unconstrained_Demand"].mean()
    old_seas_ratio = (old_seas / max(old_seas.mean(), 1e-6)).to_dict()
    return reg_base, old_seas_ratio


def _backtest_cold_start_replacements(
    train_enriched: pd.DataFrame,
    sku_df: pd.DataFrame,
    macro_clean: pd.DataFrame,
) -> dict[str, Any]:
    """Leave-one-pair-out backtest of cold-start replacement predictions on historical launches."""
    repl_pairs = sku_df[
        sku_df["Replaces_SKU"].notna() & (sku_df["Lifecycle_Status"] == "Active")
    ].copy()
    ev_idx_map = macro_clean.set_index("Date")["EV_Adoption_Index"].to_dict()
    y_true_all, y_pred_all = [], []
    evaluated_pairs = []

    for r in repl_pairs.itertuples(index=False):
        new_sku = r.SKU_ID
        old_sku = r.Replaces_SKU
        launch_d = r.Launch_Date
        new_actual = train_enriched[
            (train_enriched["SKU_ID"] == new_sku) & (train_enriched["Date"] >= launch_d)
        ].copy()
        if new_actual.empty:
            continue
        new_actual["m_since"] = [month_diff(d, launch_d) for d in new_actual["Date"]]
        new_actual = new_actual[new_actual["m_since"] < 6]
        old_hist = train_enriched[
            (train_enriched["SKU_ID"] == old_sku) & (train_enriched["Date"] < launch_d)
        ]
        if new_actual.empty or old_hist.empty:
            continue

        other_skus = sku_df[sku_df["SKU_ID"] != new_sku]
        curve_info = _estimate_replacement_curves(train_enriched, other_skus, cutoff_date=TRAIN_END)
        curve = curve_info["ramp_by_month_since_launch"]

        old_base_reg, old_seas_ratio = _estimate_predecessor_baseline(old_hist)
        ev_launch = float(ev_idx_map.get(launch_d, 1.0))

        preds = []
        for row in new_actual.itertuples(index=False):
            ramp_w = curve.get(min(int(row.m_since), 5), 1.0)
            base_val = old_base_reg.get(row.Region, 0.0) * old_seas_ratio.get(int(row.Month), 1.0)
            ev_mult = (
                float(np.clip(ev_idx_map.get(row.Date, ev_launch) / max(ev_launch, 1.0), 0.75, 1.35))
                if r.Powertrain_Application == "EV"
                else 1.0
            )
            preds.append(max(0.0, base_val * ramp_w * ev_mult))

        y_true_all.extend(new_actual["Unconstrained_Demand"].values.tolist())
        y_pred_all.extend(preds)
        evaluated_pairs.append(f"{old_sku}->{new_sku}")

    if not y_true_all:
        return {"pairs_evaluated": [], "wape_pct": 0.0, "bias_pct": 0.0}
    w, b = compute_wape_and_bias(np.array(y_true_all), np.array(y_pred_all))
    return {
        "pairs_evaluated": evaluated_pairs,
        "rows_evaluated": int(len(y_true_all)),
        "wape_pct": w,
        "bias_pct": b,
    }


def _reconcile_integer_hierarchy(
    pred_df: pd.DataFrame, target_totals: dict[Any, float]
) -> tuple[np.ndarray, pd.DataFrame]:
    """Reconcile bottom-level forecasts to Date or (Date, Product_Family) targets with largest-remainder rounding."""
    p50 = pred_df["P50_Raw"].values.astype(float).copy()
    is_active = (pred_df["Is_Post_EOL"].values == 0) & (pred_df["Is_Pre_Launch"].values == 0)
    p50 = np.where(is_active, np.maximum(0.0, p50), 0.0)

    use_family = any(isinstance(k, tuple) for k in target_totals.keys()) and ("Product_Family" in pred_df.columns)
    group_cols = ["Date", "Product_Family"] if use_family else ["Date"]

    reconciled_int = np.zeros(len(pred_df), dtype=int)
    audit_rows: list[dict[str, Any]] = []
    for grp_key, idx in sorted(pred_df.groupby(group_cols, observed=True).groups.items()):
        idx_arr = np.array(list(idx))
        vals = p50[idx_arr]
        bottom_sum = float(vals.sum())
        target = float(target_totals.get(grp_key, bottom_sum))
        if bottom_sum > 0 and target > 0:
            blended_target = int(round(0.75 * bottom_sum + 0.25 * target))
            scaled = vals * (blended_target / bottom_sum)
        else:
            blended_target = 0
            scaled = vals

        floored = np.floor(scaled).astype(int)
        remainder = blended_target - int(floored.sum())
        if remainder > 0:
            frac = scaled - floored
            frac = np.where(is_active[idx_arr] & (vals > 0), frac, -1.0)
            top_k = np.argsort(-frac)[:remainder]
            floored[top_k] += 1
        elif remainder < 0:
            frac = floored - scaled
            frac = np.where(floored > 0, frac, -1.0)
            top_k = np.argsort(-frac)[: (-remainder)]
            floored[top_k] -= 1
        reconciled_int[idx_arr] = np.maximum(0, floored)
        d_str = grp_key[0] if isinstance(grp_key, tuple) else str(grp_key)
        fam_str = grp_key[1] if isinstance(grp_key, tuple) else "All"
        audit_rows.append(
            {
                "Date": d_str,
                "Product_Family": fam_str,
                "Bottom_Up_Sum": round(bottom_sum, 2),
                "Top_Down_Target": round(target, 2),
                "Blended_Target": int(blended_target),
                "Reconciled_Sum": int(reconciled_int[idx_arr].sum()),
            }
        )
    return reconciled_int, pd.DataFrame(audit_rows)


def _apply_post_model_adjustments(
    pred_df: pd.DataFrame,
    hist_enriched: pd.DataFrame,
    sku_clean: pd.DataFrame,
    macro_clean: pd.DataFrame,
    beh_shifts: pd.DataFrame,
    ramp_curve: dict[int, float],
    cutoff_date: str,
    orion_mult: float,
) -> pd.DataFrame:
    """Apply replacement ramps, dormant-account rules, future event adjustments, and lifecycle zeros."""
    out = pred_df.copy()
    out["P50_Raw"] = out["Pred_ML"].astype(float).copy()

    # 1. Cold-start / early-launch replacement ramps for SKUs launched after cutoff or < 3m history at cutoff
    new_launch_skus = sku_clean[sku_clean["Replaces_SKU"].notna() & (sku_clean["Launch_Date"] > cutoff_date)]
    ev_idx_cut = float(macro_clean.loc[macro_clean["Date"] == cutoff_date, "EV_Adoption_Index"].iloc[0])
    ev_idx_map = macro_clean.set_index("Date")["EV_Adoption_Index"].to_dict()

    for r in new_launch_skus.itertuples(index=False):
        new_sku = r.SKU_ID
        old_sku = r.Replaces_SKU
        launch_d = r.Launch_Date
        if pd.isna(old_sku):
            continue
        old_hist = hist_enriched[hist_enriched["SKU_ID"] == old_sku]
        if old_hist.empty:
            continue
        old_base_reg, old_seas_ratio = _estimate_predecessor_baseline(old_hist)

        mask_new = (out["SKU_ID"] == new_sku) & (out["Date"] >= launch_d)
        for idx_n in out.index[mask_new]:
            reg = out.at[idx_n, "Region"]
            d = out.at[idx_n, "Date"]
            m_num = int(d[5:7])
            m_s = month_diff(d, launch_d)
            ramp_w = ramp_curve.get(min(m_s, 5), 1.0)
            base_val = old_base_reg.get(reg, 20.0) * old_seas_ratio.get(m_num, 1.0)
            ev_mult = (
                ev_idx_map.get(d, ev_idx_cut) / max(ev_idx_cut, 1.0)
                if r.Powertrain_Application == "EV"
                else 1.0
            )
            out.at[idx_n, "P50_Raw"] = max(1.0, base_val * ramp_w * ev_mult)
            # Conservation during overlap: if predecessor is still active on (d, reg), avoid double-counting
            old_mask = (out["SKU_ID"] == old_sku) & (out["Date"] == d) & (out["Region"] == reg)
            if old_mask.any() and ramp_w < 1.0:
                out.loc[old_mask, "P50_Raw"] = out.loc[old_mask, "P50_Raw"] * max(0.0, 1.0 - ramp_w)

    # 2. Enforce strict lifecycle 0s
    active_f = (out["Is_Post_EOL"] == 0) & (out["Is_Pre_Launch"] == 0)
    out.loc[~active_f, "P50_Raw"] = 0.0

    # 3. Dormant / lost account clipping (explicitly passed DataFrame, no silent try/except)
    if beh_shifts is not None and not beh_shifts.empty and "Shift_Type" in beh_shifts.columns:
        dormant = beh_shifts[beh_shifts["Shift_Type"] == "Lost / Dormant Account"]
        for _row in dormant.itertuples(index=False):
            _mask = (out["SKU_ID"] == _row.SKU_ID) & (out["Region"] == _row.Region)
            out.loc[_mask, "P50_Raw"] = 0.0

    # 4. Future-only event effect: EV-062 Orion Driveline | North America shutdown (2027-07..2027-08)
    orion_mask = (out["Is_Orion_Shutdown"] == 1) & active_f
    out.loc[orion_mask, "P50_Raw"] = out.loc[orion_mask, "P50_Raw"] * orion_mult

    return out


def _fit_top_down_ridge_targets(
    hist_enriched: pd.DataFrame,
    macro_clean: pd.DataFrame,
    target_dates: list[str],
) -> dict[tuple[str, str], float]:
    """Fit per-Product_Family non-linear Ridge models strictly on hist_enriched and predict target_dates."""
    fam_tot = (
        hist_enriched.groupby(["Date", "Product_Family"], as_index=False)["Unconstrained_Demand"]
        .sum()
        .sort_values(["Product_Family", "Date"])
    )
    all_hist_dates = sorted(hist_enriched["Date"].unique())
    d_to_t = {d: i for i, d in enumerate(all_hist_dates)}
    fut_dates_sorted = sorted(target_dates)

    agg_feats = [
        "t",
        "log_t",
        "sin1",
        "cos1",
        "sin2",
        "cos2",
        "ISM_Manufacturing_PMI",
        "New_Vehicle_Orders_Index",
        "EV_Adoption_Index",
    ]
    targets_out: dict[tuple[str, str], float] = {}
    for fam, g in fam_tot.groupby("Product_Family"):
        g = g.merge(macro_clean, on="Date", how="left").sort_values("Date")
        g["t"] = g["Date"].map(d_to_t).astype(float)
        g["log_t"] = np.log1p(g["t"])
        g["sin1"] = np.sin(2 * np.pi * g["Month"] / 12.0)
        g["cos1"] = np.cos(2 * np.pi * g["Month"] / 12.0)
        g["sin2"] = np.sin(4 * np.pi * g["Month"] / 12.0)
        g["cos2"] = np.cos(4 * np.pi * g["Month"] / 12.0)
        fit_g = g[~g["Date"].between("2020-03", "2020-06")].copy()
        if len(fit_g) < 12:
            continue
        reg = Ridge(alpha=15.0)
        reg.fit(fit_g[agg_feats], fit_g["Unconstrained_Demand"])

        fut_g = macro_clean[macro_clean["Date"].isin(fut_dates_sorted)].sort_values("Date").copy()
        fut_g["t"] = np.arange(len(all_hist_dates), len(all_hist_dates) + len(fut_g), dtype=float)
        fut_g["log_t"] = np.log1p(fut_g["t"])
        fut_g["sin1"] = np.sin(2 * np.pi * fut_g["Month"] / 12.0)
        fut_g["cos1"] = np.cos(2 * np.pi * fut_g["Month"] / 12.0)
        fut_g["sin2"] = np.sin(4 * np.pi * fut_g["Month"] / 12.0)
        fut_g["cos2"] = np.cos(4 * np.pi * fut_g["Month"] / 12.0)
        preds = np.maximum(0.0, reg.predict(fut_g[agg_feats]))
        for d_val, p_val in zip(fut_g["Date"], preds):
            targets_out[(str(d_val), str(fam))] = float(p_val)
    return targets_out


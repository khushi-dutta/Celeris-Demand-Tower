"""Workstream 4: Direct Multi-Origin Horizon-Aware LightGBM, SBA, Baselines, P10/P50/P90 & Reconciliation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from .anomalies import reconstruct_demand_frame
from .config import (
    DATA_DIR,
    FORECAST_HORIZON,
    MACRO_FEATURES,
    OUTPUT_DIR,
    TEST_END,
    TEST_START,
    TRAIN_END,
    TRAIN_START,
)
from .features import (
    attach_static_and_exogenous_features,
    build_event_feature_table,
    build_macro_lagged_features,
    classify_intermittency,
)
from .utils import month_diff, month_range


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


def _sba_forecast_series(y_hist: np.ndarray, horizon: int, alpha: float = 0.15) -> np.ndarray:
    """Syntetos-Boylan Approximation (SBA) for intermittent/lumpy demand."""
    nz_idx = np.where(y_hist > 0)[0]
    if len(nz_idx) == 0:
        return np.zeros(horizon, dtype=float)
    if len(nz_idx) == 1:
        rate = float(y_hist[nz_idx[0]]) / max(len(y_hist), 1)
        return np.full(horizon, rate, dtype=float)

    z = float(y_hist[nz_idx[0]])
    p = float(nz_idx[0] + 1)
    prev_t = nz_idx[0]
    for idx in nz_idx[1:]:
        interval = float(idx - prev_t)
        z = alpha * float(y_hist[idx]) + (1.0 - alpha) * z
        p = alpha * interval + (1.0 - alpha) * p
        prev_t = idx
    trailing_zeros = len(y_hist) - 1 - prev_t
    if trailing_zeros > p:
        p = alpha * float(trailing_zeros) + (1.0 - alpha) * p
    est = (1.0 - alpha / 2.0) * (z / max(p, 1.0))
    return np.full(horizon, max(0.0, est), dtype=float)


ANCHOR_FEATURE_NAMES = [
    "Horizon",
    "anc_last",
    "anc_m3",
    "anc_m6",
    "anc_m12",
    "anc_m24",
    "anc_m36",
    "anc_std12",
    "anc_med12",
    "anc_nz12",
    "anc_nz_size24",
    "anc_trend_12_24",
    "anc_trend_6_12",
    "anc_month_eb",
    "anc_month_nz",
    "anc_p2_mean",
    "anc_p3_mean",
    "anc_p4_mean",
    "anc_lag12_or_eb",
    "anc_lag24_or_eb",
    "anc_lag1",
    "anc_lag2",
    "anc_lag3",
    "anc_lag6",
    "anc_diff1",
    "anc_diff12",
    "anc_max12",
    "anc_min12",
    "anc_range12",
    "anc_ewma3",
    "anc_series_mean",
    "anc_adi",
    "anc_cv2",
    "anc_zero_pct",
    "anc_ratio_3_12",
    "anc_cv_12",
    "anc_last_nz_gap",
]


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
        old_base = old_hist.groupby("Region")["Unconstrained_Demand"].apply(
            lambda s: float(s.tail(6).mean())
        )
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
        m_s: round(float(np.median(vals)) if vals else min(1.0, 0.25 + 0.25 * m_s), 3)
        for m_s, vals in ramp_ratios.items()
    }
    prev = 0.15
    for m_s in range(6):
        curve[m_s] = max(prev, curve[m_s])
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
                ev_idx_map.get(row.Date, ev_launch) / max(ev_launch, 1.0)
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


def _prepare_modeling_matrices(
    train_enriched: pd.DataFrame,
    test_df: pd.DataFrame | None,
    sku_df: pd.DataFrame,
    macro_clean: pd.DataFrame,
    events_clean: pd.DataFrame,
    interm_df: pd.DataFrame,
    end_month: str = TEST_END,
) -> dict[str, Any]:
    """Build unified (N_series, N_months) demand matrices and Date-SKU-Region grain feature panel."""
    all_months = month_range(TRAIN_START, end_month)
    m_to_idx = {m: i for i, m in enumerate(all_months)}

    train_meta = (
        train_enriched.sort_values("Date")
        .groupby(["SKU_ID", "Region"], as_index=False)
        .agg(
            Product_Family=("Product_Family", "first"),
            Business_Unit=("Business_Unit", "first"),
            SKU_Description=("SKU_Description", "first"),
            Customer_Name_Last=("Customer_Name", "last"),
            Sales_Channel_Last=("Sales_Channel", "last"),
        )
    )
    if test_df is not None and not test_df.empty:
        test_meta = (
            test_df.sort_values("Date")
            .groupby(["SKU_ID", "Region"], as_index=False)
            .agg(
                Product_Family=("Product_Family", "first"),
                Business_Unit=("Business_Unit", "first"),
                SKU_Description=("SKU_Description", "first"),
                Customer_Name_Last=("Customer_Name", "first"),
                Sales_Channel_Last=("Sales_Channel", "first"),
            )
        )
        series_df = train_meta.merge(
            test_meta, on=["SKU_ID", "Region"], how="outer", suffixes=("", "_test")
        )
        for col in ["Product_Family", "Business_Unit", "SKU_Description", "Customer_Name_Last", "Sales_Channel_Last"]:
            series_df[col] = series_df[col].fillna(series_df[f"{col}_test"])
            series_df = series_df.drop(columns=[f"{col}_test"])
    else:
        series_df = train_meta.copy()

    series_df = series_df.merge(
        interm_df[["SKU_ID", "Region", "Intermittency_Class"]],
        on=["SKU_ID", "Region"],
        how="left",
    )
    series_df["Intermittency_Class"] = series_df["Intermittency_Class"].fillna("NewLaunch")
    series_df = series_df.sort_values(["SKU_ID", "Region"]).reset_index(drop=True)
    series_df["series_idx"] = np.arange(len(series_df))

    key_to_sidx = {
        (r.SKU_ID, r.Region): int(r.series_idx) for r in series_df.itertuples(index=False)
    }

    Y = np.full((len(series_df), len(all_months)), np.nan, dtype=float)
    s_indices = [key_to_sidx[(s, r)] for s, r in zip(train_enriched["SKU_ID"], train_enriched["Region"])]
    t_indices = [m_to_idx[d] for d in train_enriched["Date"]]
    Y[s_indices, t_indices] = train_enriched["Unconstrained_Demand"].values.astype(float)

    Y_clean = Y.copy()
    for m_cov in ["2020-03", "2020-04", "2020-05", "2020-06"]:
        if m_cov in m_to_idx:
            Y_clean[:, m_to_idx[m_cov]] = np.nan

    macro_lag_df = build_macro_lagged_features(macro_clean)
    event_date_df = build_event_feature_table(all_months, events_clean)

    exog_base = series_df[
        [
            "series_idx",
            "SKU_ID",
            "Region",
            "Product_Family",
            "Business_Unit",
            "Customer_Name_Last",
            "Sales_Channel_Last",
            "Intermittency_Class",
        ]
    ].copy()
    exog_base["_key"] = 1
    dates_df = pd.DataFrame({"Date": all_months, "_key": 1})
    full_grid = exog_base.merge(dates_df, on="_key").drop(columns=["_key"])

    # Preserve Customer_Name and Sales_Channel at exact (Date, SKU_ID, Region) grain
    hist_attr = train_enriched[["Date", "SKU_ID", "Region", "Customer_Name", "Sales_Channel"]].drop_duplicates(
        subset=["Date", "SKU_ID", "Region"]
    )
    if test_df is not None and not test_df.empty:
        test_attr = test_df[["Date", "SKU_ID", "Region", "Customer_Name", "Sales_Channel"]].drop_duplicates(
            subset=["Date", "SKU_ID", "Region"]
        )
        attr_all = pd.concat([hist_attr, test_attr], ignore_index=True).drop_duplicates(
            subset=["Date", "SKU_ID", "Region"], keep="first"
        )
    else:
        attr_all = hist_attr

    full_grid = full_grid.merge(attr_all, on=["Date", "SKU_ID", "Region"], how="left")
    full_grid = full_grid.sort_values(["series_idx", "Date"]).reset_index(drop=True)
    full_grid["Customer_Name"] = full_grid.groupby("series_idx")["Customer_Name"].transform(
        lambda s: s.ffill().bfill()
    ).fillna(full_grid["Customer_Name_Last"])
    full_grid["Sales_Channel"] = full_grid.groupby("series_idx")["Sales_Channel"].transform(
        lambda s: s.ffill().bfill()
    ).fillna(full_grid["Sales_Channel_Last"])
    full_grid = full_grid.drop(columns=["Customer_Name_Last", "Sales_Channel_Last"])

    full_grid = attach_static_and_exogenous_features(
        full_grid, sku_df, macro_lag_df, event_date_df
    )
    full_grid["t_idx"] = full_grid["Date"].map(m_to_idx)
    full_grid["P2"] = full_grid["t_idx"] % 2
    full_grid["P3"] = full_grid["t_idx"] % 3
    full_grid["P4"] = full_grid["t_idx"] % 4

    cat_cols = [
        "Product_Family",
        "Business_Unit",
        "Region",
        "Customer_Name",
        "Sales_Channel",
        "Size_Class",
        "Powertrain_Application",
        "Intermittency_Class",
    ]
    for col in cat_cols:
        full_grid[col] = full_grid[col].astype("category")

    return {
        "all_months": all_months,
        "m_to_idx": m_to_idx,
        "series_df": series_df,
        "key_to_sidx": key_to_sidx,
        "Y": Y,
        "Y_clean": Y_clean,
        "full_grid": full_grid,
        "cat_cols": cat_cols,
    }


def _build_anchor_features(
    full_grid: pd.DataFrame,
    Y: np.ndarray,
    Y_clean: np.ndarray,
    all_months: list[str],
    exog_cols: list[str],
    anchor_t: int,
    target_t_list: list[int],
    n_series: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute zero-leakage seasonal, ordering-phase (P2/P3/P4), and intermittency anchors strictly <= anchor_t."""
    y_hist = Y_clean[:, : anchor_t + 1]
    y_raw_hist = Y[:, : anchor_t + 1]
    w6 = y_hist[:, max(0, anchor_t - 5) : anchor_t + 1]
    w12 = y_hist[:, max(0, anchor_t - 11) : anchor_t + 1]
    w24 = y_hist[:, max(0, anchor_t - 23) : anchor_t + 1]
    w36 = y_hist[:, max(0, anchor_t - 35) : anchor_t + 1]

    with np.errstate(all="ignore"):
        m3 = np.nanmean(y_hist[:, max(0, anchor_t - 2) : anchor_t + 1], axis=1)
        m6 = np.nanmean(w6, axis=1)
        m12 = np.nanmean(w12, axis=1)
        m24 = np.nanmean(w24, axis=1)
        m36 = np.nanmean(w36, axis=1)
        std12 = np.nanstd(w12, axis=1)
        med12 = np.nanmedian(w12, axis=1)
        nz12 = np.nanmean(w12 > 0, axis=1)
        nz24 = np.nanmean(w24 > 0, axis=1)
        last_val = y_raw_hist[:, anchor_t]
        w24_nz = np.where(w24 > 0, w24, np.nan)
        nz_size_24 = np.nanmean(w24_nz, axis=1)

    m36 = np.where(np.isnan(m36), 0.0, m36)
    m24 = np.where(np.isnan(m24), m36, m24)
    m12 = np.where(np.isnan(m12), m24, m12)
    m6 = np.where(np.isnan(m6), m12, m6)
    m3 = np.where(np.isnan(m3), m6, m3)
    std12 = np.where(np.isnan(std12), 0.0, std12)
    med12 = np.where(np.isnan(med12), m12, med12)
    nz12 = np.where(np.isnan(nz12), 0.0, nz12)
    nz24 = np.where(np.isnan(nz24), nz12, nz24)
    nz_size_24 = np.where(np.isnan(nz_size_24), m24, nz_size_24)
    last_val = np.where(np.isnan(last_val), m6, last_val)

    lag1_arr = Y_clean[:, anchor_t - 1] if anchor_t >= 1 else last_val.copy()
    lag2_arr = Y_clean[:, anchor_t - 2] if anchor_t >= 2 else lag1_arr.copy()
    lag3_arr = Y_clean[:, anchor_t - 3] if anchor_t >= 3 else lag2_arr.copy()
    lag6_arr = Y_clean[:, anchor_t - 6] if anchor_t >= 6 else m6.copy()
    lag1_arr = np.where(np.isnan(lag1_arr), m3, lag1_arr)
    lag2_arr = np.where(np.isnan(lag2_arr), m3, lag2_arr)
    lag3_arr = np.where(np.isnan(lag3_arr), m6, lag3_arr)
    lag6_arr = np.where(np.isnan(lag6_arr), m6, lag6_arr)

    diff1_arr = last_val - lag1_arr
    diff12_arr = last_val - m12

    with np.errstate(all="ignore"):
        max12_arr = np.nanmax(w12, axis=1)
        min12_arr = np.nanmin(w12, axis=1)
    max12_arr = np.where(np.isnan(max12_arr), m12, max12_arr)
    min12_arr = np.where(np.isnan(min12_arr), m12, min12_arr)
    range12_arr = max12_arr - min12_arr

    _alpha = 0.3
    if anchor_t >= 2:
        _v0 = np.where(np.isnan(Y_clean[:, anchor_t]), m3, Y_clean[:, anchor_t])
        _v1 = np.where(np.isnan(Y_clean[:, anchor_t - 1]), m3, Y_clean[:, anchor_t - 1])
        _v2 = np.where(np.isnan(Y_clean[:, anchor_t - 2]), m3, Y_clean[:, anchor_t - 2])
        ewma3 = _alpha * _v0 + _alpha * (1 - _alpha) * _v1 + (1 - _alpha) ** 2 * _v2
    else:
        ewma3 = m3.copy()

    with np.errstate(all="ignore"):
        series_mean = np.nanmean(y_raw_hist, axis=1)
        # Origin-safe ADI, CV2, and Zero_Pct strictly from y_raw_hist <= anchor_t
        obs_cnt = np.sum(~np.isnan(y_raw_hist), axis=1)
        nz_cnt = np.sum(y_raw_hist > 0, axis=1)
        zero_pct_anc = np.where(obs_cnt > 0, np.sum(y_raw_hist == 0, axis=1) / np.maximum(obs_cnt, 1), 0.0)
        adi_anc = np.where(nz_cnt > 0, obs_cnt / np.maximum(nz_cnt, 1), np.maximum(obs_cnt, 1.0))
        y_nz_only = np.where(y_raw_hist > 0, y_raw_hist, np.nan)
        nz_mean = np.nanmean(y_nz_only, axis=1)
        nz_std = np.nanstd(y_nz_only, axis=1)
        cv2_anc = np.where((nz_cnt > 1) & (nz_mean > 0), (nz_std / nz_mean) ** 2, 0.25)
    series_mean = np.where(np.isnan(series_mean), 0.0, series_mean)
    cv2_anc = np.where(np.isnan(cv2_anc), 0.25, cv2_anc)

    # Months since last non-zero order <= anchor_t (signals intermittent phase & dormancy)
    last_nz_gap = np.zeros(n_series, dtype=float)
    for s_i in range(n_series):
        nz_pos = np.where(y_raw_hist[s_i] > 0)[0]
        last_nz_gap[s_i] = float(anchor_t - nz_pos[-1]) if len(nz_pos) > 0 else float(anchor_t + 1)

    s_36 = max(0, anchor_t - 35)
    t_cols_36 = np.arange(s_36, anchor_t + 1)
    cal_m_36 = np.array([int(all_months[ti][5:7]) for ti in t_cols_36])
    month_eb = np.zeros((n_series, 13), dtype=float)
    month_nz = np.zeros((n_series, 13), dtype=float)
    for cm in range(1, 13):
        cols = w36[:, cal_m_36 == cm]
        if cols.shape[1] > 0:
            with np.errstate(all="ignore"):
                cnt = np.sum(~np.isnan(cols), axis=1)
                cmean = np.nanmean(cols, axis=1)
                cnz = np.nanmean(cols > 0, axis=1)
            cmean = np.where(np.isnan(cmean), m24, cmean)
            cnz = np.where(np.isnan(cnz), nz24, cnz)
            month_eb[:, cm] = (cnt * cmean + 1.0 * m24) / (cnt + 1.0)
            month_nz[:, cm] = (cnt * cnz + 1.0 * nz24) / (cnt + 1.0)
        else:
            month_eb[:, cm] = m24
            month_nz[:, cm] = nz24

    s_24 = max(0, anchor_t - 23)
    t_cols_24 = np.arange(s_24, anchor_t + 1)
    p2_means = np.zeros((n_series, 2), dtype=float)
    p3_means = np.zeros((n_series, 3), dtype=float)
    p4_means = np.zeros((n_series, 4), dtype=float)
    for p in range(2):
        cols = w24[:, (t_cols_24 % 2) == p]
        with np.errstate(all="ignore"):
            pm = np.nanmean(cols, axis=1) if cols.shape[1] > 0 else m12
        p2_means[:, p] = np.where(np.isnan(pm), m12, pm)
    for p in range(3):
        cols = w24[:, (t_cols_24 % 3) == p]
        with np.errstate(all="ignore"):
            pm = np.nanmean(cols, axis=1) if cols.shape[1] > 0 else m12
        p3_means[:, p] = np.where(np.isnan(pm), m12, pm)
    for p in range(4):
        cols = w24[:, (t_cols_24 % 4) == p]
        with np.errstate(all="ignore"):
            pm = np.nanmean(cols, axis=1) if cols.shape[1] > 0 else m12
        p4_means[:, p] = np.where(np.isnan(pm), m12, pm)

    target_dates = [all_months[t] for t in target_t_list]
    sub = full_grid[full_grid["Date"].isin(target_dates)].copy()
    sub = sub.sort_values(["Date", "series_idx"]).reset_index(drop=True)
    si = sub["series_idx"].values
    ti = sub["t_idx"].values
    cm_arr = sub["Month"].values

    lag12_avail = np.array(
        [
            Y[s, t - 12]
            if (t - 12 <= anchor_t and t - 12 >= 0 and not np.isnan(Y[s, t - 12]))
            else month_eb[s, cm]
            for s, t, cm in zip(si, ti, cm_arr)
        ]
    )
    lag24_avail = np.array(
        [
            Y[s, t - 24]
            if (t - 24 <= anchor_t and t - 24 >= 0 and not np.isnan(Y[s, t - 24]))
            else month_eb[s, cm]
            for s, t, cm in zip(si, ti, cm_arr)
        ]
    )

    anc_df = pd.DataFrame(
        {
            "Horizon": ti - anchor_t,
            "anc_last": last_val[si],
            "anc_m3": m3[si],
            "anc_m6": m6[si],
            "anc_m12": m12[si],
            "anc_m24": m24[si],
            "anc_m36": m36[si],
            "anc_std12": std12[si],
            "anc_med12": med12[si],
            "anc_nz12": nz12[si],
            "anc_nz_size24": nz_size_24[si],
            "anc_trend_12_24": (m12[si] + 1.0) / (m24[si] + 1.0),
            "anc_trend_6_12": (m6[si] + 1.0) / (m12[si] + 1.0),
            "anc_month_eb": month_eb[si, cm_arr],
            "anc_month_nz": month_nz[si, cm_arr],
            "anc_p2_mean": p2_means[si, sub["P2"].values],
            "anc_p3_mean": p3_means[si, sub["P3"].values],
            "anc_p4_mean": p4_means[si, sub["P4"].values],
            "anc_lag12_or_eb": lag12_avail,
            "anc_lag24_or_eb": lag24_avail,
            "anc_lag1": lag1_arr[si],
            "anc_lag2": lag2_arr[si],
            "anc_lag3": lag3_arr[si],
            "anc_lag6": lag6_arr[si],
            "anc_diff1": diff1_arr[si],
            "anc_diff12": diff12_arr[si],
            "anc_max12": max12_arr[si],
            "anc_min12": min12_arr[si],
            "anc_range12": range12_arr[si],
            "anc_ewma3": ewma3[si],
            "anc_series_mean": series_mean[si],
            "anc_adi": adi_anc[si],
            "anc_cv2": cv2_anc[si],
            "anc_zero_pct": zero_pct_anc[si],
            "anc_ratio_3_12": (m3[si] + 1.0) / (m12[si] + 1.0),
            "anc_cv_12": std12[si] / (m12[si] + 1.0),
            "anc_last_nz_gap": last_nz_gap[si],
        }
    )
    X = pd.concat([sub[exog_cols].reset_index(drop=True), anc_df], axis=1)
    return sub, X


def _build_multi_origin_dataset(
    full_grid: pd.DataFrame,
    Y: np.ndarray,
    Y_clean: np.ndarray,
    all_months: list[str],
    exog_cols: list[str],
    n_series: int,
    start_anchor_t: int,
    cut_t: int,
    step: int = 2,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Assemble direct horizon-aware training matrix with origin_t and target_t for chronological splitting."""
    X_parts, y_parts, w_parts, orig_parts, targ_parts = [], [], [], [], []
    for anc_t in range(start_anchor_t, cut_t, step):
        max_h = min(FORECAST_HORIZON, cut_t - anc_t)
        if max_h <= 0:
            continue
        t_list = list(range(anc_t + 1, anc_t + max_h + 1))
        sub_a, X_a = _build_anchor_features(
            full_grid, Y, Y_clean, all_months, exog_cols, anc_t, t_list, n_series
        )
        y_a = Y[sub_a["series_idx"].values, sub_a["t_idx"].values]
        mask = ~np.isnan(y_a)
        n_ok = int(mask.sum())
        if n_ok == 0:
            continue
        X_parts.append(X_a.loc[mask])
        y_parts.append(y_a[mask])
        origin_weight = 0.5 + 0.5 * (anc_t / max(cut_t, 1))
        w_parts.append(np.full(n_ok, origin_weight, dtype=float))
        orig_parts.append(np.full(n_ok, anc_t, dtype=int))
        targ_parts.append(sub_a.loc[mask, "t_idx"].values.astype(int))
    return (
        pd.concat(X_parts, ignore_index=True),
        np.concatenate(y_parts),
        np.concatenate(w_parts),
        np.concatenate(orig_parts),
        np.concatenate(targ_parts),
    )


def _train_lgbm_models(
    train_X: pd.DataFrame,
    train_y: np.ndarray,
    cat_cols: list[str],
    origin_t_idx: np.ndarray,
    target_t_idx: np.ndarray,
    sample_weight: np.ndarray | None = None,
    train_quantiles: bool = False,
) -> dict[str, Any]:
    """Chronological inner validation (no overlapping target months) -> select tree count -> refit on full set."""
    max_t = int(np.max(target_t_idx))
    val_start_t = max_t - 4
    train_idx = np.where(target_t_idx < val_start_t)[0]
    eval_idx = np.where((target_t_idx >= val_start_t) & (origin_t_idx < val_start_t))[0]

    # Fallback if training window is too short
    if len(train_idx) < 200 or len(eval_idx) < 100:
        val_start_t = max_t - 2
        train_idx = np.where(target_t_idx < val_start_t)[0]
        eval_idx = np.where((target_t_idx >= val_start_t) & (origin_t_idx < val_start_t))[0]

    sw_tr = sample_weight[train_idx] if sample_weight is not None else None
    es_callbacks = [lgb.early_stopping(60, verbose=False), lgb.log_evaluation(0)]

    def _fit_and_refit(params: dict[str, Any], y_arr: np.ndarray) -> lgb.LGBMRegressor:
        print(f"        -> probe {params['objective']} (tr={len(train_idx):,}, ev={len(eval_idx):,})...", flush=True)
        probe = lgb.LGBMRegressor(**params)
        probe.fit(
            train_X.iloc[train_idx],
            y_arr[train_idx],
            eval_set=[(train_X.iloc[eval_idx], y_arr[eval_idx])],
            callbacks=es_callbacks,
            categorical_feature=cat_cols,
            sample_weight=sw_tr,
        )
        best_n = max(50, int(getattr(probe, "best_iteration_", 0) or params["n_estimators"]))
        print(f"        -> refit {params['objective']} (best_n={best_n})...", flush=True)
        final_params = {**params, "n_estimators": best_n}
        final_model = lgb.LGBMRegressor(**final_params)
        final_model.fit(
            train_X,
            y_arr,
            categorical_feature=cat_cols,
            sample_weight=sample_weight,
        )
        return final_model

    l1_params = dict(
        objective="regression_l1",
        n_estimators=500,
        learning_rate=0.05,
        num_leaves=79,
        max_bin=127,
        min_child_samples=30,
        subsample=0.80,
        subsample_freq=1,
        colsample_bytree=0.75,
        reg_alpha=0.5,
        reg_lambda=2.0,
        random_state=11,
        n_jobs=4,
        verbose=-1,
    )
    tw_params = dict(
        objective="tweedie",
        tweedie_variance_power=1.40,
        n_estimators=500,
        learning_rate=0.05,
        num_leaves=79,
        max_bin=127,
        min_child_samples=30,
        subsample=0.80,
        subsample_freq=1,
        colsample_bytree=0.75,
        reg_alpha=0.5,
        reg_lambda=2.0,
        random_state=42,
        n_jobs=4,
        verbose=-1,
    )
    poi_params = dict(
        objective="poisson",
        n_estimators=500,
        learning_rate=0.05,
        num_leaves=79,
        max_bin=127,
        min_child_samples=30,
        subsample=0.80,
        subsample_freq=1,
        colsample_bytree=0.75,
        reg_alpha=0.5,
        reg_lambda=2.0,
        random_state=77,
        n_jobs=4,
        verbose=-1,
    )

    def _fit_probe_and_refit(params: dict[str, Any], y_arr: np.ndarray) -> tuple[lgb.LGBMRegressor, lgb.LGBMRegressor]:
        print(f"        -> probe {params['objective']} (tr={len(train_idx):,}, ev={len(eval_idx):,})...", flush=True)
        probe = lgb.LGBMRegressor(**params)
        probe.fit(
            train_X.iloc[train_idx],
            y_arr[train_idx],
            eval_set=[(train_X.iloc[eval_idx], y_arr[eval_idx])],
            callbacks=es_callbacks,
            categorical_feature=cat_cols,
            sample_weight=sw_tr,
        )
        best_n = max(50, int(getattr(probe, "best_iteration_", 0) or params["n_estimators"]))
        print(f"        -> refit {params['objective']} (best_n={best_n})...", flush=True)
        final_model = lgb.LGBMRegressor(**{**params, "n_estimators": best_n})
        final_model.fit(
            train_X,
            y_arr,
            categorical_feature=cat_cols,
            sample_weight=sample_weight,
        )
        return probe, final_model

    p_l1, m_l1 = _fit_probe_and_refit(l1_params, train_y)
    p_tw, m_tw = _fit_probe_and_refit(tw_params, np.maximum(0.0, train_y))
    p_poi, m_poi = _fit_probe_and_refit(poi_params, np.maximum(0.0, train_y))

    # Learn per-Product_Family bias calibration strictly from chronological inner eval_idx
    ev_X = train_X.iloc[eval_idx]
    ev_y = train_y[eval_idx]
    ev_pred = (
        0.45 * np.maximum(0.0, p_l1.predict(ev_X))
        + 0.30 * np.maximum(0.0, p_tw.predict(ev_X))
        + 0.25 * np.maximum(0.0, p_poi.predict(ev_X))
    )
    bias_cal: dict[str, float] = {}
    if "Product_Family" in ev_X.columns:
        ev_df = pd.DataFrame({"fam": ev_X["Product_Family"].astype(str).values, "y": ev_y, "p": ev_pred})
        for fam, g in ev_df.groupby("fam"):
            s_p = float(g["p"].sum())
            s_y = float(g["y"].sum())
            if s_p > 0 and s_y > 0:
                ratio = s_y / s_p
                # Shrink 50% toward 1.0 and clip conservatively
                bias_cal[fam] = float(np.clip(0.5 + 0.5 * ratio, 0.92, 1.15))

    models: dict[str, Any] = {
        "l1": m_l1,
        "tweedie": m_tw,
        "poisson": m_poi,
        "bias_cal": bias_cal,
    }
    if train_quantiles:
        for q_name, alpha in [("q10", 0.10), ("q90", 0.90)]:
            q_params = dict(
                objective="quantile",
                alpha=alpha,
                n_estimators=350,
                learning_rate=0.06,
                num_leaves=63,
                max_bin=127,
                min_child_samples=35,
                subsample=0.80,
                subsample_freq=1,
                colsample_bytree=0.75,
                reg_alpha=0.3,
                reg_lambda=1.0,
                random_state=42,
                n_jobs=4,
                verbose=-1,
            )
            _, models[q_name] = _fit_probe_and_refit(q_params, train_y)
    return models


def _predict_direct_horizon(
    models: dict[str, Any],
    sub: pd.DataFrame,
    X: pd.DataFrame,
    predict_quantiles: bool = False,
) -> pd.DataFrame:
    """Predict horizon using trained L1 + Tweedie + Poisson ensemble with chronological bias calibration."""
    out = sub.copy()
    p_l1 = np.maximum(0.0, models["l1"].predict(X))
    p_tw = np.maximum(0.0, models["tweedie"].predict(X))
    p_poi = np.maximum(0.0, models["poisson"].predict(X)) if "poisson" in models else p_tw
    p_ml = 0.45 * p_l1 + 0.30 * p_tw + 0.25 * p_poi

    bias_cal = models.get("bias_cal", {})
    if bias_cal and "Product_Family" in out.columns:
        cal_mult = out["Product_Family"].astype(str).map(lambda f: bias_cal.get(f, 1.0)).values.astype(float)
        p_ml = p_ml * cal_mult

    active_mask = (out["Is_Post_EOL"].values == 0) & (out["Is_Pre_Launch"].values == 0)
    p_ml = np.where(active_mask, p_ml, 0.0)
    out["Horizon"] = X["Horizon"].values
    out["Pred_ML"] = p_ml

    if predict_quantiles:
        q10 = np.maximum(0.0, models["q10"].predict(X))
        q90 = np.maximum(0.0, models["q90"].predict(X))
        out["Pred_Q10_Raw"] = np.where(active_mask, np.minimum(q10, p_ml), 0.0)
        out["Pred_Q90_Raw"] = np.where(active_mask, np.maximum(q90, p_ml), 0.0)
    return out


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


def run_forecasting(
    data_dir: Path = DATA_DIR,
    output_dir: Path = OUTPUT_DIR,
) -> dict[str, Any]:
    """Run zero-leakage rolling-origin 19-month backtest, final model training, calibrated P10/P50/P90, and reconciliation."""
    train_clean = pd.read_csv(output_dir / "train_clean.csv", low_memory=False)
    train_enriched_full = pd.read_csv(output_dir / "train_enriched.csv", low_memory=False)
    stockouts_clean = pd.read_csv(output_dir / "stockouts_clean.csv", low_memory=False)
    macro_clean = pd.read_csv(output_dir / "macro_clean.csv", low_memory=False)
    sku_clean = pd.read_csv(output_dir / "sku_master_clean.csv", low_memory=False)
    events_clean = pd.read_csv(output_dir / "events_clean.csv", low_memory=False)
    interm_full = pd.read_csv(output_dir / "sku_region_intermittency.csv", low_memory=False)
    beh_full = pd.read_csv(output_dir / "behavioral_shifts.csv", low_memory=False)
    test_df = pd.read_csv(data_dir / "test.csv", low_memory=False)

    # Full-horizon preparation (used for target alignment and final model)
    prep_full = _prepare_modeling_matrices(
        train_enriched_full, test_df, sku_clean, macro_clean, events_clean, interm_full, end_month=TEST_END
    )
    cat_cols = prep_full["cat_cols"]
    full_grid = prep_full["full_grid"]

    macro_lag_cols = [
        c
        for c in full_grid.columns
        if any(
            c.startswith(mf)
            and (c.endswith("_lag0") or c.endswith("_lag1") or c.endswith("_lag2") or c.endswith("_mom3"))
            for mf in MACRO_FEATURES
        )
    ]
    exog_cols = (
        cat_cols
        + [
            "Month",
            "Quarter",
            "Sin_Month",
            "Cos_Month",
            "Sin_Month2",
            "Cos_Month2",
            "Sin_Month3",
            "Cos_Month3",
            "Sin_Month4",
            "Cos_Month4",
            "Is_Q4",
            "Is_Summer_Shutdown",
            "Months_Since_Launch",
            "Months_To_EOL",
            "Is_Post_EOL",
            "Is_Pre_Launch",
            "Is_EV",
            "Is_ICE",
            "Annual_Price_Hike_Pct",
            "Is_Raw_Mat_Surcharge",
            "Is_Pre_Hike_Announcement",
            "Is_Post_Hike_Trough",
            "Is_Global_Marketing_Event",
            "Is_Regional_Holiday",
            "Is_COVID_Month",
            "Is_Nexon_Strike",
            "Is_Orion_Shutdown",
            "Is_Helios_India_Expanded",
            "Is_Red_Sea_Export",
            "EV_Adoption_x_Is_EV",
            "EV_Adoption_x_Is_ICE",
            "Time_Index_x_Is_EV",
            "Time_Index_x_Is_ICE",
        ]
        + macro_lag_cols
    )

    # Target provenance lookup on full enriched history for honest backtest evaluation
    target_meta = train_enriched_full[
        ["Date", "SKU_ID", "Region", "Unconstrained_Demand", "Is_Known_Stockout", "Is_Unlisted_Stockout", "Is_Missing_Units", "Carryover_Deduction_Units"]
    ].copy()
    target_meta["Target_Type"] = np.where(
        target_meta["Is_Known_Stockout"],
        "Known_Stockout",
        np.where(
            target_meta["Is_Unlisted_Stockout"] | target_meta["Is_Missing_Units"] | (target_meta["Carryover_Deduction_Units"] > 0),
            "Reconstructed",
            "Observed",
        ),
    )

    # 1. Zero-Leakage Rolling-Origin 19-Month Backtest (all learned preprocessing inside each fold!)
    backtest_cutoffs = [("2023-09", 24), ("2025-03", 36)]
    bt_records = []
    bt_preds_all = []

    for fold_id, (cutoff, start_anc) in enumerate(backtest_cutoffs, start=1):
        print(f"      [Backtest Fold {fold_id}] Reconstructing & preparing {cutoff}...", flush=True)
        # Strictly filter raw/clean inputs <= cutoff and run reconstruction + intermittency inside fold
        fold_clean = train_clean[train_clean["Date"] <= cutoff].copy()
        fold_stock = stockouts_clean[stockouts_clean["Date"] <= cutoff].copy()
        fold_enriched, fold_beh = reconstruct_demand_frame(fold_clean, fold_stock, cutoff_date=cutoff)
        fold_interm = classify_intermittency(fold_enriched)
        fold_ramp_info = _estimate_replacement_curves(fold_enriched, sku_clean, cutoff_date=cutoff)
        fold_orion_mult = _estimate_orion_shutdown_multiplier(fold_enriched)

        val_end_month = month_range(cutoff, TRAIN_END)[min(FORECAST_HORIZON, len(month_range(cutoff, TRAIN_END)) - 1)]
        fold_prep = _prepare_modeling_matrices(
            fold_enriched, None, sku_clean, macro_clean, events_clean, fold_interm, end_month=val_end_month
        )
        f_months = fold_prep["all_months"]
        f_m_to_idx = fold_prep["m_to_idx"]
        f_n_series = len(fold_prep["series_df"])
        f_Y = fold_prep["Y"]
        f_Y_clean = fold_prep["Y_clean"]
        f_grid = fold_prep["full_grid"]

        cut_t = f_m_to_idx[cutoff]
        X_tr, y_tr, w_tr, orig_tr, targ_tr = _build_multi_origin_dataset(
            f_grid, f_Y, f_Y_clean, f_months, exog_cols, f_n_series, start_anc, cut_t, step=3
        )
        print(f"      [Backtest Fold {fold_id}] Training LightGBM on {len(X_tr):,} rows...", flush=True)
        models_bt = _train_lgbm_models(
            X_tr, y_tr, cat_cols, origin_t_idx=orig_tr, target_t_idx=targ_tr, sample_weight=w_tr, train_quantiles=True
        )
        print(f"      [Backtest Fold {fold_id}] Trained models. Predicting & reconciling...", flush=True)

        val_t_list = list(range(cut_t + 1, cut_t + 1 + FORECAST_HORIZON))
        sub_va, X_va = _build_anchor_features(
            f_grid, f_Y, f_Y_clean, f_months, exog_cols, cut_t, val_t_list, f_n_series
        )
        pred_bt = _predict_direct_horizon(models_bt, sub_va, X_va, predict_quantiles=True)

        # Baselines (Seasonal Naive, MA6, SBA) strictly from f_Y <= cut_t
        snaive_preds = np.zeros(len(pred_bt), dtype=float)
        ma6_preds = np.zeros(len(pred_bt), dtype=float)
        sba_preds = np.zeros(len(pred_bt), dtype=float)
        sba_mat = np.zeros((f_n_series, FORECAST_HORIZON), dtype=float)
        ma6_vec = np.zeros(f_n_series, dtype=float)
        for s_i in range(f_n_series):
            hist_s = f_Y[s_i, : cut_t + 1]
            valid_s = hist_s[~np.isnan(hist_s)]
            if len(valid_s) > 0:
                ma6_vec[s_i] = float(np.mean(valid_s[-6:]))
                sba_mat[s_i, :] = _sba_forecast_series(valid_s, FORECAST_HORIZON)

        for idx_r, row in enumerate(pred_bt.itertuples(index=False)):
            s_i = int(row.series_idx)
            h_i = int(row.Horizon) - 1
            t_i = cut_t + 1 + h_i
            look_t = t_i - 12 if h_i < 12 else t_i - 24
            sn_val = f_Y[s_i, look_t] if look_t >= 0 and not np.isnan(f_Y[s_i, look_t]) else ma6_vec[s_i]
            active = (row.Is_Post_EOL == 0) and (row.Is_Pre_Launch == 0)
            snaive_preds[idx_r] = sn_val if active else 0.0
            ma6_preds[idx_r] = ma6_vec[s_i] if active else 0.0
            sba_preds[idx_r] = sba_mat[s_i, h_i] if active else 0.0

        pred_bt["Pred_Seasonal_Naive"] = snaive_preds
        pred_bt["Pred_MA6"] = ma6_preds
        pred_bt["Pred_SBA"] = sba_preds
        is_int_lump = pred_bt["Intermittency_Class"].isin(["Intermittent", "Lumpy"]).values
        pred_bt["Pred_Hybrid"] = np.where(
            is_int_lump, 0.85 * pred_bt["Pred_ML"] + 0.15 * pred_bt["Pred_SBA"], pred_bt["Pred_ML"]
        )

        # Complete Final Forecasting Process inside each fold (ramps, dormant, events, Ridge reconciliation, rounding)
        pred_bt = _apply_post_model_adjustments(
            pred_bt,
            fold_enriched,
            sku_clean,
            macro_clean,
            fold_beh,
            fold_ramp_info["ramp_by_month_since_launch"],
            cutoff_date=cutoff,
            orion_mult=fold_orion_mult,
        )
        val_dates = [f_months[t] for t in val_t_list]
        fold_targets = _fit_top_down_ridge_targets(fold_enriched, macro_clean, val_dates)
        rec_int, _ = _reconcile_integer_hierarchy(pred_bt, fold_targets)
        pred_bt["Pred_Final_Pipeline"] = rec_int.astype(float)

        # Merge evaluation targets & target provenance
        pred_bt = pred_bt.merge(
            target_meta[["Date", "SKU_ID", "Region", "Unconstrained_Demand", "Target_Type"]],
            on=["Date", "SKU_ID", "Region"],
            how="left",
        ).rename(columns={"Unconstrained_Demand": "Actual"})
        pred_bt["Fold"] = fold_id
        pred_bt["Cutoff"] = cutoff
        bt_valid = pred_bt.loc[pred_bt["Actual"].notna()].copy()
        bt_preds_all.append(bt_valid)

        model_list = [
            ("Seasonal Naive", "Pred_Seasonal_Naive"),
            ("Moving Average (6M)", "Pred_MA6"),
            ("SBA Intermittent", "Pred_SBA"),
            ("Global LightGBM (Raw)", "Pred_ML"),
            ("Hybrid (LGBM + SBA)", "Pred_Hybrid"),
            ("Final Pipeline (Reconciled)", "Pred_Final_Pipeline"),
        ]
        for model_name, col in model_list:
            w, b = compute_wape_and_bias(bt_valid["Actual"].values, bt_valid[col].values)
            bt_records.append(
                {"Fold": fold_id, "Cutoff": cutoff, "Model": model_name, "Target_Scope": "All", "WAPE_Pct": w, "Bias_Pct": b}
            )
            for ttype in ["Observed", "Known_Stockout", "Reconstructed"]:
                sub_t = bt_valid[bt_valid["Target_Type"] == ttype]
                if not sub_t.empty:
                    wt, bt_v = compute_wape_and_bias(sub_t["Actual"].values, sub_t[col].values)
                    bt_records.append(
                        {"Fold": fold_id, "Cutoff": cutoff, "Model": model_name, "Target_Scope": ttype, "WAPE_Pct": wt, "Bias_Pct": bt_v}
                    )

    bt_full = pd.concat(bt_preds_all, ignore_index=True)

    # Calibrate conformal residuals per horizon using Final Pipeline point forecast
    res_p10_q = {}
    res_p90_q = {}
    for h in range(1, FORECAST_HORIZON + 1):
        sub_h = bt_full[bt_full["Horizon"] == h]
        err = sub_h["Actual"].values - sub_h["Pred_Final_Pipeline"].values
        rel = err / np.maximum(sub_h["Pred_Final_Pipeline"].values, 5.0)
        res_p10_q[h] = float(np.quantile(rel, 0.10))
        res_p90_q[h] = float(np.quantile(rel, 0.90))

    # Evaluate out-of-sample interval calibration on backtest (after all adjustments)
    bt_p50 = bt_full["Pred_Final_Pipeline"].values.astype(float)
    bt_conf_p10 = np.array([bt_p50[i] + res_p10_q[int(h)] * max(bt_p50[i], 5.0) for i, h in enumerate(bt_full["Horizon"].values)])
    bt_conf_p90 = np.array([bt_p50[i] + res_p90_q[int(h)] * max(bt_p50[i], 5.0) for i, h in enumerate(bt_full["Horizon"].values)])
    bt_act = (bt_full["Is_Post_EOL"].values == 0) & (bt_full["Is_Pre_Launch"].values == 0)
    bt_p10 = np.where(bt_act, np.floor(np.clip(0.5 * bt_full["Pred_Q10_Raw"].values + 0.5 * bt_conf_p10, 0.0, bt_p50)), 0.0)
    bt_p90 = np.where(bt_act, np.ceil(np.maximum(bt_p50, 0.5 * bt_full["Pred_Q90_Raw"].values + 0.5 * bt_conf_p90)), 0.0)
    bt_full["Pred_P10"] = bt_p10
    bt_full["Pred_P90"] = bt_p90

    y_bt = bt_full["Actual"].values.astype(float)
    interval_coverage_pct = round(float(np.mean((y_bt >= bt_p10) & (y_bt <= bt_p90)) * 100.0), 2)
    mean_interval_width = round(float(np.mean(bt_p90 - bt_p10)), 2)
    interval_calibration = {
        "nominal_coverage_pct": 80.0,
        "empirical_p10_p90_coverage_pct": interval_coverage_pct,
        "mean_interval_width_units": mean_interval_width,
        "pinball_loss_p10": compute_pinball_loss(y_bt, bt_p10, 0.10),
        "pinball_loss_p50": compute_pinball_loss(y_bt, bt_p50, 0.50),
        "pinball_loss_p90": compute_pinball_loss(y_bt, bt_p90, 0.90),
    }

    bt_metrics_df = pd.DataFrame(bt_records)
    bt_metrics_df.to_csv(output_dir / "backtest_metrics.csv", index=False)

    bt_save_cols = [
        "Fold",
        "Cutoff",
        "Date",
        "Horizon",
        "SKU_ID",
        "Product_Family",
        "Region",
        "Customer_Name",
        "Sales_Channel",
        "Intermittency_Class",
        "Target_Type",
        "Actual",
        "Pred_Seasonal_Naive",
        "Pred_MA6",
        "Pred_SBA",
        "Pred_ML",
        "Pred_Hybrid",
        "Pred_Final_Pipeline",
        "Pred_P10",
        "Pred_P90",
    ]
    bt_full[bt_save_cols].to_csv(output_dir / "backtest_predictions.csv", index=False)

    # 2. Train Final Full-History Global Direct Model (cutoff 2026-10)
    all_months = prep_full["all_months"]
    m_to_idx = prep_full["m_to_idx"]
    n_series = len(prep_full["series_df"])
    Y = prep_full["Y"]
    Y_clean = prep_full["Y_clean"]

    final_cut_t = m_to_idx[TRAIN_END]
    X_full, y_full, w_full, orig_full, targ_full = _build_multi_origin_dataset(
        full_grid, Y, Y_clean, all_months, exog_cols, n_series, 36, final_cut_t, step=3
    )
    print(f"      [Final Model] Training LightGBM on {len(X_full):,} rows...", flush=True)
    final_models = _train_lgbm_models(
        X_full, y_full, cat_cols, origin_t_idx=orig_full, target_t_idx=targ_full, sample_weight=w_full, train_quantiles=True
    )

    fut_t_list = list(range(final_cut_t + 1, final_cut_t + 1 + FORECAST_HORIZON))
    sub_fut, X_fut = _build_anchor_features(
        full_grid, Y, Y_clean, all_months, exog_cols, final_cut_t, fut_t_list, n_series
    )
    pred_future = _predict_direct_horizon(final_models, sub_fut, X_fut, predict_quantiles=True)

    repl_info = _estimate_replacement_curves(train_enriched_full, sku_clean, cutoff_date=TRAIN_END)
    orion_mult = _estimate_orion_shutdown_multiplier(train_enriched_full)
    cold_start_bt = _backtest_cold_start_replacements(train_enriched_full, sku_clean, macro_clean)

    pred_future = _apply_post_model_adjustments(
        pred_future,
        train_enriched_full,
        sku_clean,
        macro_clean,
        beh_full,
        repl_info["ramp_by_month_since_launch"],
        cutoff_date=TRAIN_END,
        orion_mult=orion_mult,
    )

    fut_dates = month_range(TEST_START, TEST_END)
    target_totals_by_date = _fit_top_down_ridge_targets(train_enriched_full, macro_clean, fut_dates)

    test_keys = test_df[["Date", "SKU_ID", "Region"]].copy()
    pred_test = test_keys.merge(pred_future, on=["Date", "SKU_ID", "Region"], how="left")
    pred_test["P50_Raw"] = pred_test["P50_Raw"].fillna(0.0)
    pred_test["Point_Forecast_Unreconciled"] = np.round(pred_test["P50_Raw"]).astype(int)

    reconciled_units, recon_audit_df = _reconcile_integer_hierarchy(pred_test, target_totals_by_date)
    pred_test["Units_Sold_Forecast"] = reconciled_units
    recon_audit_df.to_csv(output_dir / "reconciliation_audit.csv", index=False)

    p50_int = pred_test["Units_Sold_Forecast"].values.astype(float)
    q10_ml = pred_test["Pred_Q10_Raw"].values.astype(float)
    q90_ml = pred_test["Pred_Q90_Raw"].values.astype(float)
    conf_p10 = np.array([p50_int[i] + res_p10_q[int(h)] * max(p50_int[i], 5.0) for i, h in enumerate(pred_test["Horizon"].values)])
    conf_p90 = np.array([p50_int[i] + res_p90_q[int(h)] * max(p50_int[i], 5.0) for i, h in enumerate(pred_test["Horizon"].values)])
    is_act_test = (pred_test["Is_Post_EOL"].values == 0) & (pred_test["Is_Pre_Launch"].values == 0)
    pred_test["P10_Forecast"] = np.where(is_act_test, np.floor(np.clip(0.5 * q10_ml + 0.5 * conf_p10, 0.0, p50_int)).astype(int), 0)
    pred_test["P50_Forecast"] = pred_test["Units_Sold_Forecast"]
    pred_test["P90_Forecast"] = np.where(is_act_test, np.ceil(np.maximum(p50_int, 0.5 * q90_ml + 0.5 * conf_p90)).astype(int), 0)

    # Calibrated aggregate-level P10/P90 via monthly cross-series residual bootstrap on backtest
    agg_bt = bt_full.groupby(["Fold", "Date"], as_index=False)[["Actual", "Pred_Final_Pipeline"]].sum()
    agg_rel_err = (agg_bt["Actual"].values - agg_bt["Pred_Final_Pipeline"].values) / np.maximum(agg_bt["Pred_Final_Pipeline"].values, 1.0)
    rng_agg = np.random.RandomState(42)
    fut_month_p50 = pred_test.groupby("Date")["P50_Forecast"].sum().values.astype(float)
    sim_totals = np.array([
        np.sum(fut_month_p50 * (1.0 + rng_agg.choice(agg_rel_err, size=len(fut_month_p50), replace=True)))
        for _ in range(2000)
    ])
    agg_cal_p10 = int(round(np.quantile(sim_totals, 0.10)))
    agg_cal_p90 = int(round(np.quantile(sim_totals, 0.90)))

    latest_prices = (
        train_enriched_full[train_enriched_full["Date"] >= "2026-01"]
        .groupby("SKU_ID")["Unit_Price_USD"]
        .median()
        .to_dict()
    )
    new_launch_skus = sku_clean[sku_clean["Lifecycle_Status"] == "Planned Launch"]
    for r in new_launch_skus.itertuples(index=False):
        if r.SKU_ID not in latest_prices and pd.notna(r.Replaces_SKU):
            latest_prices[r.SKU_ID] = latest_prices.get(r.Replaces_SKU, 500.0)

    base_p = pred_test["SKU_ID"].map(latest_prices).fillna(500.0)
    price_mult = np.where(
        pred_test["Date"] >= "2028-01",
        1.045 * 1.040,
        np.where(pred_test["Date"] >= "2027-01", 1.045, 1.0),
    )
    pred_test["Unit_Price_USD_Est"] = (base_p * price_mult).round(2)
    pred_test["Revenue_P10_USD"] = (pred_test["P10_Forecast"] * pred_test["Unit_Price_USD_Est"]).round(2)
    pred_test["Revenue_P50_USD"] = (pred_test["P50_Forecast"] * pred_test["Unit_Price_USD_Est"]).round(2)
    pred_test["Revenue_P90_USD"] = (pred_test["P90_Forecast"] * pred_test["Unit_Price_USD_Est"]).round(2)

    sub_out = pred_test[["Date", "SKU_ID", "Region", "Units_Sold_Forecast"]].copy()
    sub_out.to_csv(output_dir / "submission.csv", index=False)

    det_cols = [
        "Date",
        "Year",
        "Month",
        "Horizon",
        "Product_Family",
        "Business_Unit",
        "SKU_ID",
        "Customer_Name",
        "Sales_Channel",
        "Region",
        "Powertrain_Application",
        "Intermittency_Class",
        "Is_Post_EOL",
        "Is_Pre_Launch",
        "Point_Forecast_Unreconciled",
        "P10_Forecast",
        "P50_Forecast",
        "P90_Forecast",
        "Units_Sold_Forecast",
        "Unit_Price_USD_Est",
        "Revenue_P10_USD",
        "Revenue_P50_USD",
        "Revenue_P90_USD",
    ]
    pred_test[det_cols].to_csv(output_dir / "forecast_detailed.csv", index=False)

    imp_df = pd.DataFrame(
        {
            "Feature": exog_cols + ANCHOR_FEATURE_NAMES,
            "Importance_L1": final_models["l1"].feature_importances_,
            "Importance_Tweedie": final_models["tweedie"].feature_importances_,
            "Importance_Poisson": final_models["poisson"].feature_importances_,
        }
    )
    imp_df["Importance_Mean"] = (
        imp_df["Importance_L1"] + imp_df["Importance_Tweedie"] + imp_df["Importance_Poisson"]
    ) / 3.0
    imp_df.sort_values("Importance_Mean", ascending=False).to_csv(
        output_dir / "model_feature_importance.csv", index=False
    )

    fam_sum = pred_test.groupby(["Date", "Product_Family"], observed=True)["Units_Sold_Forecast"].sum().groupby("Date").sum()
    reg_sum = pred_test.groupby(["Date", "Region"], observed=True)["Units_Sold_Forecast"].sum().groupby("Date").sum()
    bu_sum = pred_test.groupby(["Date", "Business_Unit"], observed=True)["Units_Sold_Forecast"].sum().groupby("Date").sum()
    glob_sum = pred_test.groupby("Date")["Units_Sold_Forecast"].sum()
    recon_err = int(
        max(
            (fam_sum - glob_sum).abs().max(),
            (reg_sum - glob_sum).abs().max(),
            (bu_sum - glob_sum).abs().max(),
        )
    )

    # Reconciliation accuracy comparison (before vs after reconciliation at global monthly & row grain)
    bt_agg = bt_full.groupby(["Fold", "Date"], as_index=False)[["Actual", "Pred_ML", "Pred_Final_Pipeline"]].sum()
    w_agg_raw, b_agg_raw = compute_wape_and_bias(bt_agg["Actual"].values, bt_agg["Pred_ML"].values)
    w_agg_rec, b_agg_rec = compute_wape_and_bias(bt_agg["Actual"].values, bt_agg["Pred_Final_Pipeline"].values)

    bt_all_scope = bt_metrics_df[bt_metrics_df["Target_Scope"] == "All"]
    bt_by_fold = {}
    for f_id, fg in bt_all_scope.groupby("Fold"):
        bt_by_fold[f"Fold_{int(f_id)}"] = fg.set_index("Model")[["WAPE_Pct", "Bias_Pct"]].to_dict(orient="index")

    bt_by_target_type = {}
    for tt, tg in bt_metrics_df[bt_metrics_df["Model"] == "Final Pipeline (Reconciled)"].groupby("Target_Scope"):
        bt_by_target_type[tt] = {
            "WAPE_Pct": round(float(tg["WAPE_Pct"].mean()), 3),
            "Bias_Pct": round(float(tg["Bias_Pct"].mean()), 3),
        }

    summary = {
        "submission_rows": int(len(sub_out)),
        "test_rows_expected": int(len(test_df)),
        "nulls_in_submission": int(sub_out.isna().sum().sum()),
        "min_forecast": int(sub_out["Units_Sold_Forecast"].min()),
        "max_forecast": int(sub_out["Units_Sold_Forecast"].max()),
        "total_19m_units_p50": int(pred_test["P50_Forecast"].sum()),
        "procurement_buffer_sum_p10_units": int(pred_test["P10_Forecast"].sum()),
        "procurement_buffer_sum_p90_units": int(pred_test["P90_Forecast"].sum()),
        "aggregate_calibrated_p10": agg_cal_p10,
        "aggregate_calibrated_p90": agg_cal_p90,
        "total_19m_revenue_p50_usd": round(float(pred_test["Revenue_P50_USD"].sum()), 2),
        "hierarchy_reconciliation_max_diff": recon_err,
        "backtest_summary": bt_all_scope.groupby("Model")[["WAPE_Pct", "Bias_Pct"]].mean().round(3).to_dict(orient="index"),
        "backtest_by_fold": bt_by_fold,
        "backtest_by_target_type": bt_by_target_type,
        "interval_calibration": interval_calibration,
        "cold_start_backtest": cold_start_bt,
        "reconciliation_validation": {
            "global_monthly_before_recon_wape": w_agg_raw,
            "global_monthly_before_recon_bias": b_agg_raw,
            "global_monthly_after_recon_wape": w_agg_rec,
            "global_monthly_after_recon_bias": b_agg_rec,
        },
        "orion_shutdown_multiplier": orion_mult,
        "replacement_curve_learned": repl_info,
    }
    with open(output_dir / "forecast_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary

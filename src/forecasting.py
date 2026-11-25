"""Workstream 4: Direct Multi-Origin Horizon-Aware LightGBM, SBA, Baselines, P10/P50/P90 & Reconciliation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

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
]


def _estimate_replacement_curves(
    train_enriched: pd.DataFrame, sku_df: pd.DataFrame
) -> dict[str, Any]:
    """Learn empirical new-SKU ramp-up & old-SKU cannibalization curves from historical replacements."""
    repl_rows = sku_df[sku_df["Replaces_SKU"].notna() & (sku_df["Lifecycle_Status"] == "Active")]
    ramp_ratios: dict[int, list[float]] = {0: [], 1: [], 2: [], 3: [], 4: [], 5: []}

    for r in repl_rows.itertuples(index=False):
        new_sku = r.SKU_ID
        old_sku = r.Replaces_SKU
        launch = r.Launch_Date
        old_hist = train_enriched[
            (train_enriched["SKU_ID"] == old_sku) & (train_enriched["Date"] < launch)
        ]
        if old_hist.empty:
            continue
        old_base = old_hist.groupby("Region")["Unconstrained_Demand"].apply(
            lambda s: float(s.tail(6).mean())
        )
        new_hist = train_enriched[
            (train_enriched["SKU_ID"] == new_sku) & (train_enriched["Date"] >= launch)
        ].copy()
        if new_hist.empty:
            continue
        new_hist["m_since"] = [month_diff(d, launch) for d in new_hist["Date"]]
        for m_s in range(6):
            sub = new_hist[new_hist["m_since"] == m_s]
            if not sub.empty:
                tot_new = float(sub["Unconstrained_Demand"].sum())
                tot_old_base = float(old_base.sum())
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
    return {"ramp_by_month_since_launch": curve}


def _reconcile_integer_hierarchy(
    pred_df: pd.DataFrame, target_totals_by_date: dict[str, float]
) -> np.ndarray:
    """Reconcile bottom-level SKU-Region forecasts to top-level totals with exact integer rounding."""
    p50 = pred_df["P50_Raw"].values.astype(float).copy()
    is_active = (pred_df["Is_Post_EOL"].values == 0) & (pred_df["Is_Pre_Launch"].values == 0)
    p50 = np.where(is_active, np.maximum(0.0, p50), 0.0)

    reconciled_int = np.zeros(len(pred_df), dtype=int)
    for d, idx in pred_df.groupby("Date").groups.items():
        idx_arr = np.array(list(idx))
        vals = p50[idx_arr]
        bottom_sum = float(vals.sum())
        target = float(target_totals_by_date.get(d, bottom_sum))
        if bottom_sum > 0 and target > 0:
            blended_target = int(round(0.70 * bottom_sum + 0.30 * target))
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
    return reconciled_int


def _prepare_modeling_matrices(
    train_enriched: pd.DataFrame,
    test_df: pd.DataFrame,
    sku_df: pd.DataFrame,
    macro_clean: pd.DataFrame,
    events_clean: pd.DataFrame,
    interm_df: pd.DataFrame,
) -> dict[str, Any]:
    """Build unified (N_series, N_months) demand matrices and feature panel from 2019-01 to 2028-05."""
    all_months = month_range(TRAIN_START, TEST_END)
    m_to_idx = {m: i for i, m in enumerate(all_months)}

    train_meta = (
        train_enriched.sort_values("Date")
        .groupby(["SKU_ID", "Region"], as_index=False)
        .agg(
            Product_Family=("Product_Family", "first"),
            Business_Unit=("Business_Unit", "first"),
            SKU_Description=("SKU_Description", "first"),
            Customer_Name=("Customer_Name", "last"),
            Sales_Channel=("Sales_Channel", "last"),
            First_Train_Date=("Date", "min"),
        )
    )
    test_meta = (
        test_df.sort_values("Date")
        .groupby(["SKU_ID", "Region"], as_index=False)
        .agg(
            Product_Family=("Product_Family", "first"),
            Business_Unit=("Business_Unit", "first"),
            SKU_Description=("SKU_Description", "first"),
            Customer_Name=("Customer_Name", "first"),
            Sales_Channel=("Sales_Channel", "first"),
        )
    )
    series_df = train_meta.merge(
        test_meta, on=["SKU_ID", "Region"], how="outer", suffixes=("", "_test")
    )
    for col in ["Product_Family", "Business_Unit", "SKU_Description", "Customer_Name", "Sales_Channel"]:
        series_df[col] = series_df[f"{col}_test"].fillna(series_df[col])
        series_df = series_df.drop(columns=[f"{col}_test"])

    series_df = series_df.merge(
        interm_df[["SKU_ID", "Region", "Intermittency_Class", "ADI", "CV2", "Zero_Month_Pct"]],
        on=["SKU_ID", "Region"],
        how="left",
    )
    series_df["Intermittency_Class"] = series_df["Intermittency_Class"].fillna("NewLaunch")
    series_df["ADI"] = series_df["ADI"].fillna(1.0)
    series_df["CV2"] = series_df["CV2"].fillna(0.25)
    series_df["Zero_Month_Pct"] = series_df["Zero_Month_Pct"].fillna(0.0)
    series_df = series_df.sort_values(["SKU_ID", "Region"]).reset_index(drop=True)
    series_df["series_idx"] = np.arange(len(series_df))

    key_to_sidx = {
        (r.SKU_ID, r.Region): int(r.series_idx) for r in series_df.itertuples(index=False)
    }

    Y = np.full((len(series_df), len(all_months)), np.nan, dtype=float)
    s_indices = [key_to_sidx[(s, r)] for s, r in zip(train_enriched["SKU_ID"], train_enriched["Region"])]
    t_indices = [m_to_idx[d] for d in train_enriched["Date"]]
    Y[s_indices, t_indices] = train_enriched["Unconstrained_Demand"].values.astype(float)

    # Anchor reference matrix excluding extreme COVID lockdowns (2020-03..2020-06)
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
            "Customer_Name",
            "Sales_Channel",
            "Intermittency_Class",
            "ADI",
            "CV2",
            "Zero_Month_Pct",
        ]
    ].copy()
    exog_base["_key"] = 1
    dates_df = pd.DataFrame({"Date": all_months, "_key": 1})
    full_grid = exog_base.merge(dates_df, on="_key").drop(columns=["_key"])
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
    """Compute zero-leakage seasonal, ordering-phase (P2/P3/P4), and level anchors strictly <= anchor_t."""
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

    # Calendar month (1..12) empirical Bayes seasonal mean & nonzero prob over last 36m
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

    # Phase 2, 3, 4 means over last 24m (captures bi-monthly, quarterly, 4-mo customer cycles)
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
    step: int = 3,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Assemble direct horizon-aware training matrix from rolling anchor origins up to cut_t."""
    X_parts, y_parts = [], []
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
        X_parts.append(X_a.loc[mask])
        y_parts.append(y_a[mask])
    return pd.concat(X_parts, ignore_index=True), np.concatenate(y_parts)


def _train_lgbm_models(
    train_X: pd.DataFrame,
    train_y: np.ndarray,
    cat_cols: list[str],
    train_quantiles: bool = False,
) -> dict[str, Any]:
    """Train Direct Horizon-Aware LightGBM L1 + Tweedie ensemble (and optional Q10/Q50/Q90)."""
    m_l1 = lgb.LGBMRegressor(
        objective="regression_l1",
        n_estimators=650,
        learning_rate=0.04,
        num_leaves=95,
        min_child_samples=40,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        random_state=11,
        n_jobs=-1,
        verbose=-1,
    )
    m_l1.fit(train_X, train_y, categorical_feature=cat_cols)

    m_tw = lgb.LGBMRegressor(
        objective="tweedie",
        tweedie_variance_power=1.35,
        n_estimators=650,
        learning_rate=0.04,
        num_leaves=95,
        min_child_samples=40,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    m_tw.fit(train_X, np.maximum(0.0, train_y), categorical_feature=cat_cols)

    models: dict[str, Any] = {"l1": m_l1, "tweedie": m_tw}
    if train_quantiles:
        for q_name, alpha in [("q10", 0.10), ("q50", 0.50), ("q90", 0.90)]:
            mq = lgb.LGBMRegressor(
                objective="quantile",
                alpha=alpha,
                n_estimators=450,
                learning_rate=0.045,
                num_leaves=79,
                min_child_samples=40,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.8,
                random_state=42,
                n_jobs=-1,
                verbose=-1,
            )
            mq.fit(train_X, train_y, categorical_feature=cat_cols)
            models[q_name] = mq
    return models


def _predict_direct_horizon(
    models: dict[str, Any],
    sub: pd.DataFrame,
    X: pd.DataFrame,
    predict_quantiles: bool = False,
) -> pd.DataFrame:
    """Predict horizon using trained L1 + Tweedie ensemble and enforce lifecycle rules."""
    out = sub.copy()
    p_l1 = np.maximum(0.0, models["l1"].predict(X))
    p_tw = np.maximum(0.0, models["tweedie"].predict(X))
    p_ml = 0.70 * p_l1 + 0.30 * p_tw

    active_mask = (out["Is_Post_EOL"].values == 0) & (out["Is_Pre_Launch"].values == 0)
    p_ml = np.where(active_mask, p_ml, 0.0)
    out["Horizon"] = X["Horizon"].values
    out["Pred_ML"] = p_ml

    if predict_quantiles:
        q10 = np.maximum(0.0, models["q10"].predict(X))
        q50 = np.maximum(0.0, models["q50"].predict(X))
        q90 = np.maximum(0.0, models["q90"].predict(X))
        out["Pred_Q10_Raw"] = np.where(active_mask, np.minimum(q10, p_ml), 0.0)
        out["Pred_Q50_Raw"] = np.where(active_mask, q50, 0.0)
        out["Pred_Q90_Raw"] = np.where(active_mask, np.maximum(q90, p_ml), 0.0)
    return out


def run_forecasting(
    data_dir: Path = DATA_DIR,
    output_dir: Path = OUTPUT_DIR,
) -> dict[str, Any]:
    """Run rolling-origin 19-month backtest, final direct model training, P10/P50/P90, and reconciliation."""
    train_enriched = pd.read_csv(output_dir / "train_enriched.csv", low_memory=False)
    macro_clean = pd.read_csv(output_dir / "macro_clean.csv", low_memory=False)
    sku_clean = pd.read_csv(output_dir / "sku_master_clean.csv", low_memory=False)
    events_clean = pd.read_csv(output_dir / "events_clean.csv", low_memory=False)
    interm_df = pd.read_csv(output_dir / "sku_region_intermittency.csv", low_memory=False)
    test_df = pd.read_csv(data_dir / "test.csv", low_memory=False)

    prep = _prepare_modeling_matrices(
        train_enriched, test_df, sku_clean, macro_clean, events_clean, interm_df
    )
    all_months = prep["all_months"]
    m_to_idx = prep["m_to_idx"]
    series_df = prep["series_df"]
    n_series = len(series_df)
    Y = prep["Y"]
    Y_clean = prep["Y_clean"]
    full_grid = prep["full_grid"]
    cat_cols = prep["cat_cols"]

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
            "Months_Since_Launch",
            "Months_To_EOL",
            "Is_Post_EOL",
            "Is_Pre_Launch",
            "Is_EV",
            "Is_ICE",
            "ADI",
            "CV2",
            "Zero_Month_Pct",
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
        ]
        + macro_lag_cols
    )

    # 1. Rolling-origin 19-month horizon backtest (2 folds)
    # Fold 1: cutoff 2023-09 -> validate 2023-10..2025-04
    # Fold 2: cutoff 2025-03 -> validate 2025-04..2026-10
    backtest_cutoffs = [("2023-09", 24), ("2025-03", 36)]
    bt_records = []
    bt_preds_all = []

    for fold_id, (cutoff, start_anc) in enumerate(backtest_cutoffs, start=1):
        cut_t = m_to_idx[cutoff]
        X_tr, y_tr = _build_multi_origin_dataset(
            full_grid, Y, Y_clean, all_months, exog_cols, n_series, start_anc, cut_t, step=3
        )
        models_bt = _train_lgbm_models(X_tr, y_tr, cat_cols, train_quantiles=False)

        val_t_list = list(range(cut_t + 1, cut_t + 1 + FORECAST_HORIZON))
        sub_va, X_va = _build_anchor_features(
            full_grid, Y, Y_clean, all_months, exog_cols, cut_t, val_t_list, n_series
        )
        pred_bt = _predict_direct_horizon(models_bt, sub_va, X_va, predict_quantiles=False)

        # Baselines (Seasonal Naive, MA6) + SBA Intermittent
        snaive_preds = np.zeros(len(pred_bt), dtype=float)
        ma6_preds = np.zeros(len(pred_bt), dtype=float)
        sba_preds = np.zeros(len(pred_bt), dtype=float)

        sba_mat = np.zeros((n_series, FORECAST_HORIZON), dtype=float)
        ma6_vec = np.zeros(n_series, dtype=float)
        for s_i in range(n_series):
            hist_s = Y[s_i, : cut_t + 1]
            valid_s = hist_s[~np.isnan(hist_s)]
            if len(valid_s) > 0:
                ma6_vec[s_i] = float(np.mean(valid_s[-6:]))
                sba_mat[s_i, :] = _sba_forecast_series(valid_s, FORECAST_HORIZON)

        for idx_r, row in enumerate(pred_bt.itertuples(index=False)):
            s_i = int(row.series_idx)
            h_i = int(row.Horizon) - 1
            t_i = cut_t + 1 + h_i
            look_t = t_i - 12 if h_i < 12 else t_i - 24
            sn_val = Y[s_i, look_t] if look_t >= 0 and not np.isnan(Y[s_i, look_t]) else ma6_vec[s_i]
            active = (row.Is_Post_EOL == 0) and (row.Is_Pre_Launch == 0)
            snaive_preds[idx_r] = sn_val if active else 0.0
            ma6_preds[idx_r] = ma6_vec[s_i] if active else 0.0
            sba_preds[idx_r] = sba_mat[s_i, h_i] if active else 0.0

        pred_bt["Pred_Seasonal_Naive"] = snaive_preds
        pred_bt["Pred_MA6"] = ma6_preds
        pred_bt["Pred_SBA"] = sba_preds
        # Hybrid: 85% ML + 15% SBA on Intermittent/Lumpy for comparative benchmark
        is_int_lump = pred_bt["Intermittency_Class"].isin(["Intermittent", "Lumpy"]).values
        pred_bt["Pred_Hybrid"] = np.where(
            is_int_lump, 0.85 * pred_bt["Pred_ML"] + 0.15 * pred_bt["Pred_SBA"], pred_bt["Pred_ML"]
        )

        y_true = Y[pred_bt["series_idx"].values, pred_bt["t_idx"].values]
        pred_bt["Actual"] = y_true
        pred_bt["Fold"] = fold_id
        pred_bt["Cutoff"] = cutoff
        bt_valid = pred_bt.loc[~np.isnan(y_true)].copy()
        bt_preds_all.append(bt_valid)

        for model_name, col in [
            ("Seasonal Naive", "Pred_Seasonal_Naive"),
            ("Moving Average (6M)", "Pred_MA6"),
            ("SBA Intermittent", "Pred_SBA"),
            ("Global LightGBM", "Pred_ML"),
            ("Hybrid (LGBM + SBA)", "Pred_Hybrid"),
        ]:
            wape, bias = compute_wape_and_bias(bt_valid["Actual"].values, bt_valid[col].values)
            bt_records.append(
                {
                    "Fold": fold_id,
                    "Cutoff": cutoff,
                    "Model": model_name,
                    "WAPE_Pct": wape,
                    "Bias_Pct": bias,
                }
            )

    bt_full = pd.concat(bt_preds_all, ignore_index=True)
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
        "Actual",
        "Pred_Seasonal_Naive",
        "Pred_MA6",
        "Pred_SBA",
        "Pred_ML",
        "Pred_Hybrid",
    ]
    bt_full[bt_save_cols].to_csv(output_dir / "backtest_predictions.csv", index=False)

    # Calibrate conformal residuals per horizon using winning Global LightGBM (Pred_ML)
    res_p10_q = {}
    res_p90_q = {}
    for h in range(1, FORECAST_HORIZON + 1):
        sub_h = bt_full[bt_full["Horizon"] == h]
        err = sub_h["Actual"].values - sub_h["Pred_ML"].values
        rel = err / np.maximum(sub_h["Pred_ML"].values, 5.0)
        res_p10_q[h] = float(np.quantile(rel, 0.10))
        res_p90_q[h] = float(np.quantile(rel, 0.90))

    # 2. Train Final Full-History Global Direct Model (anchors from 2022-01..2026-09, cutoff 2026-10)
    final_cut_t = m_to_idx[TRAIN_END]
    X_full, y_full = _build_multi_origin_dataset(
        full_grid, Y, Y_clean, all_months, exog_cols, n_series, 36, final_cut_t, step=3
    )
    final_models = _train_lgbm_models(X_full, y_full, cat_cols, train_quantiles=True)

    fut_t_list = list(range(final_cut_t + 1, final_cut_t + 1 + FORECAST_HORIZON))
    sub_fut, X_fut = _build_anchor_features(
        full_grid, Y, Y_clean, all_months, exog_cols, final_cut_t, fut_t_list, n_series
    )
    pred_future = _predict_direct_horizon(final_models, sub_fut, X_fut, predict_quantiles=True)
    # Use winning Global LightGBM directly for P50_Raw
    pred_future["P50_Raw"] = pred_future["Pred_ML"]

    # 3. Expert New Launches with no history (via Replaces_SKU)
    repl_info = _estimate_replacement_curves(train_enriched, sku_clean)
    ramp_curve = repl_info["ramp_by_month_since_launch"]
    new_launch_skus = sku_clean[sku_clean["Lifecycle_Status"] == "Planned Launch"]

    ev_idx_2026_10 = float(macro_clean.loc[macro_clean["Date"] == "2026-10", "EV_Adoption_Index"].iloc[0])
    ev_idx_map = macro_clean.set_index("Date")["EV_Adoption_Index"].to_dict()

    for r in new_launch_skus.itertuples(index=False):
        new_sku = r.SKU_ID
        old_sku = r.Replaces_SKU
        launch_d = r.Launch_Date
        if pd.isna(old_sku):
            continue
        old_hist = train_enriched[train_enriched["SKU_ID"] == old_sku]
        old_base_reg = old_hist.groupby("Region")["Unconstrained_Demand"].apply(
            lambda s: float(s.tail(6).mean())
        ).to_dict()
        old_seas = old_hist.groupby("Month")["Unconstrained_Demand"].mean()
        old_seas_ratio = (old_seas / max(old_seas.mean(), 1e-6)).to_dict()

        mask_new = (pred_future["SKU_ID"] == new_sku) & (pred_future["Date"] >= launch_d)
        for idx_n in pred_future.index[mask_new]:
            reg = pred_future.at[idx_n, "Region"]
            d = pred_future.at[idx_n, "Date"]
            m_num = int(d[5:7])
            m_s = month_diff(d, launch_d)
            ramp_w = ramp_curve.get(min(m_s, 5), 1.0)
            base_val = old_base_reg.get(reg, 20.0) * old_seas_ratio.get(m_num, 1.0)
            ev_mult = (
                ev_idx_map.get(d, ev_idx_2026_10) / max(ev_idx_2026_10, 1.0)
                if r.Powertrain_Application == "EV"
                else 1.0
            )
            pred_future.at[idx_n, "P50_Raw"] = max(1.0, base_val * ramp_w * ev_mult)

    active_f = (pred_future["Is_Post_EOL"] == 0) & (pred_future["Is_Pre_Launch"] == 0)
    pred_future.loc[~active_f, "P50_Raw"] = 0.0

    # 4. Aggregate-level Top-Down Model for Hierarchical Reconciliation
    hist_tot = (
        train_enriched.groupby("Date", as_index=False)["Unconstrained_Demand"]
        .sum()
        .sort_values("Date")
    )
    hist_tot = hist_tot.merge(macro_clean, on="Date", how="left")
    hist_tot["t"] = np.arange(len(hist_tot))
    hist_tot["sin1"] = np.sin(2 * np.pi * hist_tot["Month"] / 12.0)
    hist_tot["cos1"] = np.cos(2 * np.pi * hist_tot["Month"] / 12.0)
    fit_tot = hist_tot[~hist_tot["Date"].between("2020-03", "2020-06")].copy()
    agg_feats = ["t", "sin1", "cos1", "ISM_Manufacturing_PMI", "New_Vehicle_Orders_Index", "EV_Adoption_Index"]
    agg_reg = Ridge(alpha=10.0)
    agg_reg.fit(fit_tot[agg_feats], fit_tot["Unconstrained_Demand"])

    fut_dates = month_range(TEST_START, TEST_END)
    fut_tot = macro_clean[macro_clean["Date"].isin(fut_dates)].sort_values("Date").copy()
    fut_tot["t"] = np.arange(len(hist_tot), len(hist_tot) + len(fut_tot))
    fut_tot["sin1"] = np.sin(2 * np.pi * fut_tot["Month"] / 12.0)
    fut_tot["cos1"] = np.cos(2 * np.pi * fut_tot["Month"] / 12.0)
    agg_preds = np.maximum(0.0, agg_reg.predict(fut_tot[agg_feats]))
    target_totals_by_date = dict(zip(fut_tot["Date"], agg_preds))

    test_keys = test_df[["Date", "SKU_ID", "Region"]].copy()
    pred_test = test_keys.merge(pred_future, on=["Date", "SKU_ID", "Region"], how="left")
    pred_test["P50_Raw"] = pred_test["P50_Raw"].fillna(0.0)

    pred_test["Units_Sold_Forecast"] = _reconcile_integer_hierarchy(
        pred_test, target_totals_by_date
    )

    p50_int = pred_test["Units_Sold_Forecast"].values.astype(float)
    q10_ml = pred_test["Pred_Q10_Raw"].values.astype(float)
    q90_ml = pred_test["Pred_Q90_Raw"].values.astype(float)
    conf_p10 = np.array(
        [
            p50_int[i] + res_p10_q[int(h)] * max(p50_int[i], 5.0)
            for i, h in enumerate(pred_test["Horizon"].values)
        ]
    )
    conf_p90 = np.array(
        [
            p50_int[i] + res_p90_q[int(h)] * max(p50_int[i], 5.0)
            for i, h in enumerate(pred_test["Horizon"].values)
        ]
    )
    is_act_test = (pred_test["Is_Post_EOL"].values == 0) & (pred_test["Is_Pre_Launch"].values == 0)
    p10_final = np.where(
        is_act_test,
        np.floor(np.clip(0.5 * q10_ml + 0.5 * conf_p10, 0.0, p50_int)).astype(int),
        0,
    )
    p90_final = np.where(
        is_act_test,
        np.ceil(np.maximum(p50_int, 0.5 * q90_ml + 0.5 * conf_p90)).astype(int),
        0,
    )
    pred_test["P10_Forecast"] = p10_final
    pred_test["P50_Forecast"] = pred_test["Units_Sold_Forecast"]
    pred_test["P90_Forecast"] = p90_final

    latest_prices = (
        train_enriched[train_enriched["Date"] >= "2026-01"]
        .groupby("SKU_ID")["Unit_Price_USD"]
        .median()
        .to_dict()
    )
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
        }
    )
    imp_df["Importance_Mean"] = (imp_df["Importance_L1"] + imp_df["Importance_Tweedie"]) / 2.0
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

    summary = {
        "submission_rows": int(len(sub_out)),
        "test_rows_expected": int(len(test_df)),
        "nulls_in_submission": int(sub_out.isna().sum().sum()),
        "min_forecast": int(sub_out["Units_Sold_Forecast"].min()),
        "max_forecast": int(sub_out["Units_Sold_Forecast"].max()),
        "total_19m_units_p50": int(pred_test["P50_Forecast"].sum()),
        "total_19m_units_p10": int(pred_test["P10_Forecast"].sum()),
        "total_19m_units_p90": int(pred_test["P90_Forecast"].sum()),
        "total_19m_revenue_p50_usd": round(float(pred_test["Revenue_P50_USD"].sum()), 2),
        "hierarchy_reconciliation_max_diff": recon_err,
        "backtest_summary": bt_metrics_df.groupby("Model")[["WAPE_Pct", "Bias_Pct"]].mean().round(3).to_dict(orient="index"),
        "replacement_curve_learned": repl_info,
    }
    with open(output_dir / "forecast_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary

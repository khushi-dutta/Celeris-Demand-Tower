"""Workstream 2: Anomaly detection, stockout unconstrained demand, and behavioral shifts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import OUTPUT_DIR, TRAIN_END


def _infer_unlisted_stockouts(
    df: pd.DataFrame,
    local_base: pd.Series,
    is_ela_shortage: pd.Series,
    is_red_sea: pd.Series,
    is_covid: pd.Series,
) -> tuple[pd.Series, pd.Series]:
    """Infer unlisted stockouts conservatively, preserving normal intermittent zeros.

    Only infers an unlisted stockout when:
    1. There is supporting supply-event evidence (EV-019 ELA shortage or EV-039 Red Sea Export),
       AND the series is not a normal multi-month intermittent series whose zero matches its cycle, OR
    2. A historically continuous (non-intermittent: zero_pct < 0.15, local_base >= 8) series drops
       below 45% of baseline outside COVID and rebounds > 1.25x in the next month.
    Returns (is_unlisted_mask, supporting_event_series).
    """
    u_temp = df["_u_temp"].astype(float)
    # Compute historical zero rate and median inter-order gap per (SKU_ID, Region)
    zero_pct = df.groupby(["SKU_ID", "Region"])["_u_temp"].transform(
        lambda s: float((s == 0).mean())
    )
    is_continuous = zero_pct < 0.15

    next_u = df.groupby(["SKU_ID", "Region"])["_u_temp"].shift(-1).fillna(local_base)

    # Supply-event backed detections (preserve zeros if series is intermittent with >40% zeros and no partial shipment)
    ela_mask = (
        (~df["Is_Known_Stockout"])
        & is_ela_shortage
        & (local_base >= 8)
        & (u_temp < 0.70 * local_base)
        & ((u_temp > 0) | (zero_pct < 0.35))
    )
    red_sea_mask = (
        (~df["Is_Known_Stockout"])
        & is_red_sea
        & (local_base >= 8)
        & (u_temp < 0.65 * local_base)
        & ((u_temp > 0) | (zero_pct < 0.35))
    )
    # Continuous-series sharp drop + next-month rebound (never triggered on intermittent series)
    rebound_mask = (
        (~df["Is_Known_Stockout"])
        & (~is_covid)
        & (~ela_mask)
        & (~red_sea_mask)
        & is_continuous
        & (local_base >= 8)
        & (u_temp < 0.45 * local_base)
        & (next_u > 1.25 * local_base)
    )

    unlisted = ela_mask | red_sea_mask | rebound_mask
    supp_event = pd.Series("", index=df.index, dtype=object)
    supp_event = supp_event.where(~ela_mask, "EV-019 Semiconductor Allocation")
    supp_event = supp_event.where(~red_sea_mask, "EV-039 Red Sea Logistics")
    supp_event = supp_event.where(~rebound_mask, "Supply Drop + Rebound (Continuous Series)")
    return unlisted, supp_event


def _detect_behavioral_shifts(
    df: pd.DataFrame,
    cutoff_date: str = TRAIN_END,
) -> pd.DataFrame:
    """Detect customer switches, rolling change-point ordering-cycle shifts, and dormant accounts."""
    behavioral_shifts: list[dict[str, Any]] = []
    for (sku_id, reg), g in df.groupby(["SKU_ID", "Region"], sort=False):
        g = g.sort_values("Date")
        u = g["Unconstrained_Demand"].values.astype(float)
        dates = g["Date"].values
        custs = g["Customer_Name"].values

        # 1. Customer switches
        unique_custs = pd.unique(custs)
        if len(unique_custs) > 1:
            change_idx = np.where(custs[1:] != custs[:-1])[0] + 1
            for ci in change_idx:
                pre_mean = float(np.mean(u[max(0, ci - 6) : ci])) if ci > 0 else 0.0
                post_mean = float(np.mean(u[ci : min(len(u), ci + 6)]))
                behavioral_shifts.append(
                    {
                        "SKU_ID": sku_id,
                        "Region": reg,
                        "Shift_Type": "Customer Switch",
                        "Effective_Date": str(dates[ci]),
                        "Detail": f"{custs[ci-1]} -> {custs[ci]}",
                        "Pre_Mean_Units": round(pre_mean, 1),
                        "Post_Mean_Units": round(post_mean, 1),
                        "Confidence": "Observed",
                    }
                )

        # 2. Rolling change-point ordering-cycle detection (12-month sliding windows)
        nz_idx = np.where(u > 0)[0]
        if len(nz_idx) >= 8 and len(u) >= 24:
            best_cp = None
            best_score = 0.0
            best_g1 = 1.0
            best_g2 = 1.0
            for cp in range(12, len(u) - 11):
                nz_pre = nz_idx[nz_idx < cp]
                nz_post = nz_idx[nz_idx >= cp]
                if len(nz_pre) < 4 or len(nz_post) < 4:
                    continue
                # Use trailing 18m before cp and leading 18m after cp for local precision
                nz_pre_loc = nz_pre[nz_pre >= max(0, cp - 18)]
                nz_post_loc = nz_post[nz_post < min(len(u), cp + 18)]
                if len(nz_pre_loc) < 3 or len(nz_post_loc) < 3:
                    continue
                g1 = float(np.median(np.diff(nz_pre_loc)))
                g2 = float(np.median(np.diff(nz_post_loc)))
                diff_g = abs(g2 - g1)
                if diff_g >= 1.0 and max(g1, g2) >= 2.0:
                    # Score by gap magnitude and active-rate shift
                    z_pre = float(np.mean(u[max(0, cp - 12) : cp] == 0))
                    z_post = float(np.mean(u[cp : min(len(u), cp + 12)] == 0))
                    score = diff_g + abs(z_post - z_pre)
                    if score > best_score:
                        best_score = score
                        best_cp = cp
                        best_g1 = g1
                        best_g2 = g2

            if best_cp is not None:
                behavioral_shifts.append(
                    {
                        "SKU_ID": sku_id,
                        "Region": reg,
                        "Shift_Type": "Ordering-Cycle Change",
                        "Effective_Date": str(dates[best_cp]),
                        "Detail": (
                            f"Rolling median order interval shifted from {best_g1:.1f} mo "
                            f"to {best_g2:.1f} mo at {dates[best_cp]}"
                        ),
                        "Pre_Mean_Units": round(float(np.mean(u[:best_cp])), 1),
                        "Post_Mean_Units": round(float(np.mean(u[best_cp:])), 1),
                        "Confidence": "Medium" if best_score < 2.0 else "High",
                    }
                )

        # 3. Lost / dormant accounts (stronger evidence: >=6 trailing zeros, >=6 prior nonzero months,
        # and trailing zero run >= 2.5x historical max inter-order gap)
        if len(u) >= 12 and str(dates[-1]) == cutoff_date:
            eol = g["Master_EOL_Date"].iloc[0] if "Master_EOL_Date" in g.columns else np.nan
            if pd.isna(eol) and len(nz_idx) >= 6:
                trailing_zeros = int(len(u) - 1 - nz_idx[-1])
                hist_gaps = np.diff(nz_idx) if len(nz_idx) > 1 else np.array([1])
                max_hist_gap = int(np.max(hist_gaps))
                prior_mean = float(np.mean(u[: nz_idx[-1] + 1]))
                if trailing_zeros >= 6 and trailing_zeros >= max(6, int(2.5 * max_hist_gap)) and prior_mean > 2.0:
                    last_nz = str(dates[nz_idx[-1]])
                    behavioral_shifts.append(
                        {
                            "SKU_ID": sku_id,
                            "Region": reg,
                            "Shift_Type": "Lost / Dormant Account",
                            "Effective_Date": last_nz,
                            "Detail": (
                                f"{trailing_zeros} trailing zero months through {cutoff_date} "
                                f"(max prior gap {max_hist_gap} mo, prior avg {prior_mean:.1f}/mo)"
                            ),
                            "Pre_Mean_Units": round(prior_mean, 1),
                            "Post_Mean_Units": 0.0,
                            "Confidence": "High" if trailing_zeros >= 9 else "Medium",
                        }
                    )

    return pd.DataFrame(behavioral_shifts)


def reconstruct_demand_frame(
    df_in: pd.DataFrame,
    stock_in: pd.DataFrame,
    cutoff_date: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reconstruct unconstrained demand & behavioral shifts strictly using data <= cutoff_date."""
    df = df_in.copy()
    stock = stock_in.copy()
    if cutoff_date is not None:
        df = df[df["Date"] <= cutoff_date].copy()
        stock = stock[stock["Date"] <= cutoff_date].copy()

    df = df.sort_values(["SKU_ID", "Region", "Date"]).reset_index(drop=True)

    st_cols = [
        "Date",
        "SKU_ID",
        "Region",
        "Requested_Units",
        "Carried_In_Units",
        "Shipped_Units",
        "Backordered_Units",
        "Lost_Units",
        "Fill_Rate_Pct",
        "Stockout_Days",
        "Reason",
    ]
    df = df.merge(stock[st_cols], on=["Date", "SKU_ID", "Region"], how="left")
    df["Is_Known_Stockout"] = df["Requested_Units"].notna()

    u_base = df["Units_Sold_Imputed"].astype(float).copy()
    u_known_unconstrained = np.where(df["Is_Known_Stockout"], df["Requested_Units"], u_base)
    df["_u_temp"] = u_known_unconstrained

    is_ela_shortage = (df["Product_Family"] == "Electrical Assemblies") & df["Date"].between(
        "2021-03", "2022-09"
    )
    is_red_sea = (df["Sales_Channel"] == "Export") & df["Date"].between("2024-01", "2024-03")
    is_covid = (
        ((df["Region"] == "Asia Pacific") & df["Date"].between("2020-02", "2020-03"))
        | ((df["Region"] == "Europe") & df["Date"].between("2020-03", "2020-05"))
        | (
            df["Region"].isin(["India", "Latin America", "North America"])
            & df["Date"].between("2020-04", "2020-06")
        )
    )

    clean_mask = (~df["Is_Known_Stockout"]) & (~is_ela_shortage) & (~is_covid) & (~df["Is_Missing_Units"])
    df["_u_clean_ref"] = df["_u_temp"].where(clean_mask, np.nan)
    local_base = df.groupby(["SKU_ID", "Region"])["_u_clean_ref"].transform(
        lambda s: s.interpolate(method="linear", limit_direction="both")
        .rolling(window=7, center=True, min_periods=1)
        .median()
    )
    local_base = local_base.fillna(
        df.groupby(["SKU_ID", "Region"])["_u_temp"].transform("median")
    ).fillna(0.0)
    df["Local_Baseline_Units"] = local_base.round(2)

    unlisted_stockout, supp_event = _infer_unlisted_stockouts(
        df, local_base, is_ela_shortage, is_red_sea, is_covid
    )
    df["Is_Unlisted_Stockout"] = unlisted_stockout

    unconstrained = u_known_unconstrained.copy()
    unconstrained = np.where(
        unlisted_stockout, np.maximum(u_base, np.round(local_base)), unconstrained
    )

    # Explicit backorder carryover deduction to avoid double-counting catch-up shipments
    carryover_deduction = np.zeros(len(df), dtype=float)
    prev_known_bo = (
        df.groupby(["SKU_ID", "Region"])["Backordered_Units"].shift(1).fillna(0.0).values
    )
    prev_uplift = (
        df.assign(_up=np.maximum(0.0, unconstrained - u_base))
        .groupby(["SKU_ID", "Region"])["_up"]
        .shift(1)
        .fillna(0.0)
        .values
    )
    prev_unlisted = (
        df.groupby(["SKU_ID", "Region"])["Is_Unlisted_Stockout"]
        .shift(1)
        .fillna(False)
        .astype(bool)
        .values
    )

    # Case A: Known backorder from t-1 carried into non-stockout month t
    known_carry_mask = (
        (~df["Is_Known_Stockout"].values)
        & (prev_known_bo > 0)
        & (unconstrained > local_base.values)
    )
    carryover_deduction = np.where(
        known_carry_mask,
        np.minimum(prev_known_bo, np.maximum(0.0, unconstrained - local_base.values)),
        carryover_deduction,
    )

    # Case B: Inferred unlisted stockout at t-1 followed by catch-up spike at t
    inferred_carry_mask = (
        (~df["Is_Known_Stockout"].values)
        & (~unlisted_stockout.values)
        & prev_unlisted
        & (prev_uplift > 0)
        & (unconstrained > 1.15 * local_base.values)
    )
    carryover_deduction = np.where(
        inferred_carry_mask,
        np.minimum(prev_uplift, np.maximum(0.0, unconstrained - local_base.values)),
        carryover_deduction,
    )

    carryover_int = np.round(carryover_deduction).astype(int)
    unconstrained_adj = np.maximum(0.0, np.round(unconstrained) - carryover_int)
    df["Unconstrained_Demand"] = unconstrained_adj.clip(min=0).astype(int)
    df["Carryover_Deduction_Units"] = carryover_int
    df["Original_Shipped_Units"] = df["Units_Sold_Raw"].fillna(df["Units_Sold_Imputed"])
    df["Corrected_Shipped_Units"] = df["Units_Sold_Imputed"]
    df["Adjustment_Amount"] = df["Unconstrained_Demand"] - df["Units_Sold_Imputed"]
    df["Estimated_Lost_Or_Unmet_Units"] = np.maximum(
        0, df["Unconstrained_Demand"] - df["Units_Sold_Imputed"]
    )

    # Provenance columns
    df["Reconstruction_Method"] = np.where(
        df["Is_Known_Stockout"],
        "Known_Stockout_Requested",
        np.where(
            df["Is_Unlisted_Stockout"],
            "Inferred_Supply_Shortage",
            np.where(
                df["Carryover_Deduction_Units"] > 0,
                "Carryover_Deduction",
                np.where(df["Is_Missing_Units"], "Cycle_Aware_Imputation", "Observed"),
            ),
        ),
    )
    df["Supporting_Event"] = np.where(
        df["Is_Known_Stockout"],
        "inventory_stockouts.csv: " + df["Reason"].fillna("Stockout").astype(str),
        np.where(
            df["Is_Unlisted_Stockout"],
            supp_event,
            np.where(
                df["Carryover_Deduction_Units"] > 0,
                "Prior-month backorder carryover",
                "",
            ),
        ),
    )
    df["Reconstruction_Confidence"] = np.where(
        df["Is_Known_Stockout"],
        "Confirmed",
        np.where(
            df["Is_Unlisted_Stockout"],
            "Suspected",
            np.where(
                df["Carryover_Deduction_Units"] > 0,
                "Suspected (Carryover-Adjusted)",
                np.where(df["Is_Missing_Units"], "Imputed", "Observed"),
            ),
        ),
    )

    eff_cutoff = cutoff_date if cutoff_date is not None else str(df["Date"].max())
    beh_df = _detect_behavioral_shifts(df, cutoff_date=eff_cutoff)
    df = df.drop(columns=["_u_temp", "_u_clean_ref"])
    return df, beh_df


def _validate_shortage_inference(df_enriched: pd.DataFrame) -> dict[str, Any]:
    """Validate unlisted stockout inference by hiding known stockouts and testing intermittent false positives."""
    known = df_enriched[df_enriched["Is_Known_Stockout"]].copy()
    if known.empty:
        return {"known_stockout_masked_count": 0}

    # Test how well local_base approximates Requested_Units when known stockouts are hidden
    y_req = known["Requested_Units"].values.astype(float)
    y_ship = known["Units_Sold_Imputed"].values.astype(float)
    y_est = np.maximum(y_ship, np.round(known["Local_Baseline_Units"].values.astype(float)))
    denom = float(np.sum(np.abs(y_req)))
    wape_est = float(np.sum(np.abs(y_req - y_est)) / denom * 100.0) if denom > 0 else 0.0
    bias_est = float(np.sum(y_est - y_req) / denom * 100.0) if denom > 0 else 0.0

    # Measure false-positive rate on normal intermittent series (zero_pct >= 0.30, not in ELA/RedSea/known)
    zero_pct_s = df_enriched.groupby(["SKU_ID", "Region"])["Units_Sold_Imputed"].transform(
        lambda s: float((s == 0).mean())
    )
    normal_interm = df_enriched[
        (~df_enriched["Is_Known_Stockout"]) & (zero_pct_s >= 0.30)
    ]
    fp_rate = (
        float(normal_interm["Is_Unlisted_Stockout"].mean() * 100.0)
        if len(normal_interm) > 0
        else 0.0
    )
    return {
        "known_stockout_masked_count": int(len(known)),
        "baseline_reconstruction_wape_pct": round(wape_est, 2),
        "baseline_reconstruction_bias_pct": round(bias_est, 2),
        "intermittent_series_rows_checked": int(len(normal_interm)),
        "intermittent_false_positive_pct": round(fp_rate, 3),
    }


def detect_and_reconstruct(
    output_dir: Path = OUTPUT_DIR,
    cutoff_date: str = TRAIN_END,
) -> dict[str, Any]:
    """Run anomaly detection, stockout reconstruction, and behavioral shift audits."""
    df_clean = pd.read_csv(output_dir / "train_clean.csv", low_memory=False)
    stock = pd.read_csv(output_dir / "stockouts_clean.csv", low_memory=False)
    events = pd.read_csv(output_dir / "events_clean.csv", low_memory=False)

    df, beh_df = reconstruct_demand_frame(df_clean, stock, cutoff_date=cutoff_date)
    local_base = df["Local_Baseline_Units"].astype(float)

    # Robust statistical outlier detection on Unconstrained_Demand
    def _mad_z(s: pd.Series) -> pd.Series:
        med = s.median()
        mad = (s - med).abs().median()
        scale = max(1.4826 * mad, max(1.0, 0.15 * med))
        return (s - med) / scale

    df["Robust_Z"] = df.groupby(["SKU_ID", "Region"])["Unconstrained_Demand"].transform(_mad_z).round(2)
    ratio_to_base = df["Unconstrained_Demand"] / np.maximum(local_base, 1.0)

    is_covid = (
        ((df["Region"] == "Asia Pacific") & df["Date"].between("2020-02", "2020-03"))
        | ((df["Region"] == "Europe") & df["Date"].between("2020-03", "2020-05"))
        | (
            df["Region"].isin(["India", "Latin America", "North America"])
            & df["Date"].between("2020-04", "2020-06")
        )
    )
    is_early_buy = df["Date"].isin(["2022-11", "2022-12"]) & (ratio_to_base > 1.35)
    is_post_hike_dip = df["Date"].isin(["2023-01", "2023-02"]) & (ratio_to_base < 0.75) & (local_base >= 5)
    is_nexon_strike = (
        (df["Customer_Name"] == "Nexon Motor Group")
        & (df["Region"] == "Europe")
        & df["Date"].between("2023-10", "2023-11")
    )
    is_helios_stepup = (
        (df["Customer_Name"] == "Helios Auto Parts")
        & (df["Region"] == "India")
        & (df["Date"] == "2025-09")
    )
    is_red_sea = (df["Sales_Channel"] == "Export") & df["Date"].between("2024-01", "2024-03")

    # Holidays from events_calendar
    holiday_events = events[events["Event_Type"] == "Holiday"]
    holiday_keys = set()
    for ev in holiday_events.itertuples(index=False):
        if pd.notna(ev.Scope_Region):
            holiday_keys.add((ev.Start_YM, ev.Scope_Region, ev.Description))
            if pd.notna(ev.End_YM):
                holiday_keys.add((ev.End_YM, ev.Scope_Region, ev.Description))
    hol_df = pd.DataFrame(list(holiday_keys), columns=["Date", "Region", "Holiday_Desc"]).drop_duplicates(
        subset=["Date", "Region"]
    )
    df = df.merge(hol_df, on=["Date", "Region"], how="left")
    is_holiday = df["Holiday_Desc"].notna()

    register_records: list[dict[str, Any]] = []

    def _add_records(mask: pd.Series, category: str, anom_type: str, reason_col_or_str: Any, action: str) -> None:
        sub = df[mask.fillna(False).astype(bool)]
        if sub.empty:
            return
        reasons = (
            sub[reason_col_or_str].astype(str).tolist()
            if isinstance(reason_col_or_str, str) and reason_col_or_str in sub.columns
            else [str(reason_col_or_str)] * len(sub)
        )
        for row, rsn in zip(sub.itertuples(index=False), reasons):
            register_records.append(
                {
                    "Date": row.Date,
                    "SKU_ID": row.SKU_ID,
                    "Product_Family": row.Product_Family,
                    "Region": row.Region,
                    "Customer_Name": row.Customer_Name,
                    "Sales_Channel": row.Sales_Channel,
                    "Category": category,
                    "Anomaly_Type": anom_type,
                    "Reason": rsn,
                    "Action_Taken": action,
                    "Units_Sold_Cleaned": int(row.Units_Sold_Imputed),
                    "Unconstrained_Demand": int(row.Unconstrained_Demand),
                    "Baseline_Units": float(row.Local_Baseline_Units),
                    "Robust_Z": float(row.Robust_Z),
                }
            )

    _add_records(df["Was_Negative_Units"], "Data Error", "Negative Units Sign-Flip", "Negative shipment/revenue pair", "Fixed sign to positive")
    _add_records(df["Was_Unit_Scale_Fixed"], "Data Error", "Unit Scale Error (10x/100x)", "Units_Sold 10x/100x higher than Revenue/Price", "Reconciled from Revenue / Canonical Price")
    _add_records(df["Is_Missing_Units"] & ~df["Is_Missing_Row"], "Data Error", "Missing Units (ERP Migration)", "EV-033 Latin America ERP migration or dropped quantity", "Imputed via lifecycle/cycle-aware baseline")
    _add_records(df["Is_Missing_Row"], "Data Error", "Missing Record Row", "Missing internal month between active periods (Rule 3)", "Inserted row & imputed lifecycle/cycle-aware baseline")
    _add_records(df["Pre_Launch_Contradiction"], "Master Data Conflict", "Pre-Launch Transactions", "Sales recorded prior to sku_master Launch_Date", "Retained transactions; flagged master-data launch mismatch")
    if "Post_EOL_Contradiction" in df.columns:
        _add_records(df["Post_EOL_Contradiction"], "Master Data Conflict", "Post-EOL Transactions", "Sales recorded after sku_master EOL_Date", "Retained transactions; flagged master-data EOL mismatch")

    _add_records(df["Is_Known_Stockout"], "Supply Constraint", "Known Stockout", "Reason", "Replaced constrained Units_Sold with Requested_Units")
    _add_records(df["Is_Unlisted_Stockout"], "Supply Constraint", "Unlisted Stockout (Inferred)", "Supporting_Event", "Reconstructed unconstrained demand from clean baseline")
    _add_records(df["Carryover_Deduction_Units"] > 0, "Supply Constraint", "Backorder Carryover Adjustment", "Supporting_Event", "Deducted prior-month backorder carryover from catch-up month")
    _add_records(is_covid, "Real Event", "COVID-19 Lockdown", "EV-009..EV-013 Regional pandemic plant closures", "Modeled via COVID disruption features")
    _add_records(is_early_buy, "Real Event", "Early Buying (Pre-Price Hike)", "EV-030 Pull-forward before Jan 2023 ~9% price increase", "Modeled via pre-hike announcement feature")
    _add_records(is_post_hike_dip, "Real Event", "Post-Price Hike Trough", "Payback dip following Dec 2022 early buying", "Modeled via post-hike indicator")
    _add_records(is_nexon_strike, "Real Event", "Customer Labour Strike", "EV-038 Nexon Motor Group Europe assembly strike", "Modeled via strike indicator")
    _add_records(is_red_sea, "Real Event", "Logistics Disruption", "EV-039 Red Sea Export shipping delay", "Modeled via logistics disruption feature")
    _add_records(is_helios_stepup, "Real Event", "Capacity Step-Up", "EV-052 Helios Auto Parts India second assembly line", "Modeled as permanent structural break")

    explained = (
        df["Is_Known_Stockout"]
        | df["Is_Unlisted_Stockout"]
        | is_covid
        | is_early_buy
        | is_nexon_strike
        | is_helios_stepup
        | df["Is_Missing_Units"]
    )
    one_off_spike = (~explained) & (df["Robust_Z"] > 4.0) & (ratio_to_base > 2.2) & (df["Unconstrained_Demand"] >= 10)
    _add_records(one_off_spike, "Real Event / Outlier", "One-Off Demand Spike", "Statistical outlier (>4 MAD & >2.2x baseline)", "Retained and flagged; excluded from clean reference baseline")

    df["Primary_Anomaly_Flag"] = "Normal"
    df.loc[is_holiday, "Primary_Anomaly_Flag"] = "Holiday"
    df.loc[is_covid, "Primary_Anomaly_Flag"] = "COVID-19 Disruption"
    df.loc[is_early_buy, "Primary_Anomaly_Flag"] = "Early Buying (Price Hike)"
    df.loc[is_nexon_strike, "Primary_Anomaly_Flag"] = "Customer Strike"
    df.loc[is_red_sea, "Primary_Anomaly_Flag"] = "Red Sea Logistics"
    df.loc[df["Is_Known_Stockout"], "Primary_Anomaly_Flag"] = "Known Stockout"
    df.loc[df["Is_Unlisted_Stockout"], "Primary_Anomaly_Flag"] = "Unlisted Stockout"
    df.loc[one_off_spike, "Primary_Anomaly_Flag"] = "One-Off Spike"
    df.loc[df["Is_Missing_Units"], "Primary_Anomaly_Flag"] = "Imputed Missing Data"

    reg_df = pd.DataFrame(register_records)
    df.to_csv(output_dir / "train_enriched.csv", index=False)
    reg_df.to_csv(output_dir / "anomaly_register.csv", index=False)
    beh_df.to_csv(output_dir / "behavioral_shifts.csv", index=False)

    tot_demand = float(df["Unconstrained_Demand"].sum())
    confirmed_units = int(df.loc[df["Is_Known_Stockout"], "Estimated_Lost_Or_Unmet_Units"].sum())
    suspected_units = int(df.loc[df["Is_Unlisted_Stockout"], "Estimated_Lost_Or_Unmet_Units"].sum())
    imputed_units = int(df.loc[df["Is_Missing_Units"] & ~df["Is_Known_Stockout"] & ~df["Is_Unlisted_Stockout"], "Unconstrained_Demand"].sum())
    est_total = confirmed_units + suspected_units + imputed_units

    summary = {
        "train_enriched_rows": int(len(df)),
        "known_stockouts": int(df["Is_Known_Stockout"].sum()),
        "unlisted_stockouts_detected": int(df["Is_Unlisted_Stockout"].sum()),
        "unlisted_stockouts_on_zero_months": int(((df["Units_Sold_Imputed"] == 0) & df["Is_Unlisted_Stockout"]).sum()),
        "carryover_deducted_rows": int((df["Carryover_Deduction_Units"] > 0).sum()),
        "carryover_deducted_units": int(df["Carryover_Deduction_Units"].sum()),
        "confirmed_shortage_units": confirmed_units,
        "suspected_shortage_units": suspected_units,
        "imputed_missing_units": imputed_units,
        "total_unmet_units_reconstructed": int(df["Estimated_Lost_Or_Unmet_Units"].sum()),
        "pct_total_demand_from_estimation": round(est_total / max(tot_demand, 1.0) * 100.0, 2),
        "shortage_inference_validation": _validate_shortage_inference(df),
        "anomaly_register_rows": int(len(reg_df)),
        "anomaly_counts_by_type": {
            str(k): int(v) for k, v in reg_df["Anomaly_Type"].value_counts().items()
        } if not reg_df.empty else {},
        "behavioral_shifts_rows": int(len(beh_df)),
        "behavioral_shifts_by_type": {
            str(k): int(v) for k, v in beh_df["Shift_Type"].value_counts().items()
        } if not beh_df.empty else {},
    }
    with open(output_dir / "anomaly_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary

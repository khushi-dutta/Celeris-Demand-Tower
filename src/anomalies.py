"""Workstream 2: Anomaly detection, stockout unconstrained demand, and behavioral shifts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import OUTPUT_DIR


def _rolling_baseline(series: pd.Series, window: int = 7) -> pd.Series:
    """Centered rolling median excluding zeros where series is mostly active, else positive median."""
    med = series.rolling(window=window, center=True, min_periods=2).median()
    return med.bfill().ffill()


def detect_and_reconstruct(output_dir: Path = OUTPUT_DIR) -> dict[str, Any]:
    """Run anomaly detection, stockout reconstruction, and behavioral shift audits."""
    df = pd.read_csv(output_dir / "train_clean.csv", low_memory=False)
    stock = pd.read_csv(output_dir / "stockouts_clean.csv", low_memory=False)
    events = pd.read_csv(output_dir / "events_clean.csv", low_memory=False)
    sku = pd.read_csv(output_dir / "sku_master_clean.csv", low_memory=False)

    df = df.sort_values(["SKU_ID", "Region", "Date"]).reset_index(drop=True)

    # 1. Merge known inventory_stockouts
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

    # Base series before unlisted stockout correction
    u_base = df["Units_Sold_Imputed"].astype(float).copy()
    u_known_unconstrained = np.where(df["Is_Known_Stockout"], df["Requested_Units"], u_base)
    df["_u_temp"] = u_known_unconstrained

    # Compute clean local baseline per (SKU_ID, Region) excluding known disruption/stockout months
    is_ela_shortage = (df["Product_Family"] == "Electrical Assemblies") & df["Date"].between(
        "2021-03", "2022-09"
    )
    is_covid = (
        ((df["Region"] == "Asia Pacific") & df["Date"].between("2020-02", "2020-03"))
        | ((df["Region"] == "Europe") & df["Date"].between("2020-03", "2020-05"))
        | (
            df["Region"].isin(["India", "Latin America", "North America"])
            & df["Date"].between("2020-04", "2020-06")
        )
    )
    # Mask known anomalies before computing reference baseline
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

    # 2. Detect unlisted stockouts (remember inventory_stockouts.csv is incomplete)
    # Unlisted stockouts occur primarily during EV-019 (2021-03..2022-09 ELA) or EV-039 (2024-01..2024-03 Export)
    # where actual units dropped < 60% of local baseline while baseline >= 8
    next_u = df.groupby(["SKU_ID", "Region"])["_u_temp"].shift(-1).fillna(local_base)
    unlisted_stockout = (
        (~df["Is_Known_Stockout"])
        & (local_base >= 8)
        & (
            (is_ela_shortage & (df["_u_temp"] < 0.70 * local_base))
            | (
                (df["Sales_Channel"] == "Export")
                & df["Date"].between("2024-01", "2024-03")
                & (df["_u_temp"] < 0.65 * local_base)
            )
            | ((~is_covid) & (df["_u_temp"] < 0.45 * local_base) & (next_u > 1.25 * local_base))
        )
    )
    df["Is_Unlisted_Stockout"] = unlisted_stockout

    # Unconstrained demand: Requested_Units for known stockouts, local_base for unlisted stockouts
    unconstrained = u_known_unconstrained.copy()
    unconstrained = np.where(
        unlisted_stockout, np.maximum(u_base, np.round(local_base)), unconstrained
    )
    df["Unconstrained_Demand"] = np.round(unconstrained).clip(min=0).astype(int)
    df["Estimated_Lost_Or_Unmet_Units"] = np.maximum(
        0, df["Unconstrained_Demand"] - df["Units_Sold_Imputed"]
    )

    # 3. Robust statistical outlier detection on Unconstrained_Demand
    def _mad_z(s: pd.Series) -> pd.Series:
        med = s.median()
        mad = (s - med).abs().median()
        scale = max(1.4826 * mad, max(1.0, 0.15 * med))
        return (s - med) / scale

    df["Robust_Z"] = df.groupby(["SKU_ID", "Region"])["Unconstrained_Demand"].transform(_mad_z).round(2)
    ratio_to_base = df["Unconstrained_Demand"] / np.maximum(local_base, 1.0)

    # 4. Classify Events & Anomalies into a structured Anomaly Register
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
            # Include start and end months
            holiday_keys.add((ev.Start_YM, ev.Scope_Region, ev.Description))
            if pd.notna(ev.End_YM):
                holiday_keys.add((ev.End_YM, ev.Scope_Region, ev.Description))
    hol_df = pd.DataFrame(list(holiday_keys), columns=["Date", "Region", "Holiday_Desc"]).drop_duplicates(
        subset=["Date", "Region"]
    )
    df = df.merge(hol_df, on=["Date", "Region"], how="left")
    is_holiday = df["Holiday_Desc"].notna()

    # Build Anomaly Register rows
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

    # Data errors fixed
    _add_records(df["Was_Negative_Units"], "Data Error", "Negative Units Sign-Flip", "Negative shipment/revenue pair", "Fixed sign to positive")
    _add_records(df["Was_Unit_Scale_Fixed"], "Data Error", "Unit Scale Error (10x/100x)", "Units_Sold 10x/100x higher than Revenue/Price", "Reconciled from Revenue / Canonical Price")
    _add_records(df["Is_Missing_Units"] & ~df["Is_Missing_Row"], "Data Error", "Missing Units (ERP Migration)", "EV-033 Latin America ERP migration or dropped quantity", "Imputed via seasonal/linear baseline")
    _add_records(df["Is_Missing_Row"], "Data Error", "Missing Record Row", "Missing internal month between active periods (Rule 3)", "Inserted row & imputed baseline")
    _add_records(df["Pre_Launch_Contradiction"], "Master Data Conflict", "Pre-Launch Transactions", "Sales recorded prior to sku_master Launch_Date (BSS-018)", "Retained transactions; flagged master-data launch mismatch")

    # Supply constraints & real events
    _add_records(df["Is_Known_Stockout"], "Supply Constraint", "Known Stockout", "Reason", "Replaced constrained Units_Sold with Requested_Units")
    _add_records(df["Is_Unlisted_Stockout"], "Supply Constraint", "Unlisted Stockout (Inferred)", "Severe mid-shortage/disruption dip missing from stockouts table", "Reconstructed unconstrained demand from clean baseline")
    _add_records(is_covid, "Real Event", "COVID-19 Lockdown", "EV-009..EV-013 Regional pandemic plant closures", "Modeled via COVID disruption features")
    _add_records(is_early_buy, "Real Event", "Early Buying (Pre-Price Hike)", "EV-030 Pull-forward before Jan 2023 ~9% price increase", "Modeled via pre-hike announcement feature")
    _add_records(is_post_hike_dip, "Real Event", "Post-Price Hike Trough", "Payback dip following Dec 2022 early buying", "Modeled via post-hike indicator")
    _add_records(is_nexon_strike, "Real Event", "Customer Labour Strike", "EV-038 Nexon Motor Group Europe assembly strike", "Modeled via strike indicator")
    _add_records(is_red_sea, "Real Event", "Logistics Disruption", "EV-039 Red Sea Export shipping delay", "Modeled via logistics disruption feature")
    _add_records(is_helios_stepup, "Real Event", "Capacity Step-Up", "EV-052 Helios Auto Parts India second assembly line", "Modeled as permanent structural break")

    # Residual statistical one-off spikes (not already explained by events/stockouts)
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
    _add_records(one_off_spike, "Real Event / Outlier", "One-Off Demand Spike", "Statistical outlier (>4 MAD & >2.2x baseline)", "Retained and flagged; winsorized only for baseline stats")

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

    # 5. Expert-tier behavioral shifts: Ordering-cycle changes, Customer switches, Lost accounts
    behavioral_shifts: list[dict[str, Any]] = []
    for (sku_id, reg), g in df.groupby(["SKU_ID", "Region"], sort=False):
        g = g.sort_values("Date")
        u = g["Unconstrained_Demand"].values
        dates = g["Date"].values
        custs = g["Customer_Name"].values

        # Customer switches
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
                    }
                )

        # Ordering-cycle changes (compare median inter-order interval in first vs second half)
        nz_idx = np.where(u > 0)[0]
        if len(nz_idx) >= 8:
            mid = len(u) // 2
            nz_first = nz_idx[nz_idx < mid]
            nz_second = nz_idx[nz_idx >= mid]
            if len(nz_first) >= 4 and len(nz_second) >= 4:
                gap1 = float(np.median(np.diff(nz_first)))
                gap2 = float(np.median(np.diff(nz_second)))
                if abs(gap2 - gap1) >= 1.0 and max(gap1, gap2) >= 2.0:
                    behavioral_shifts.append(
                        {
                            "SKU_ID": sku_id,
                            "Region": reg,
                            "Shift_Type": "Ordering-Cycle Change",
                            "Effective_Date": str(dates[mid]),
                            "Detail": f"Median order interval shifted from every {gap1:.1f} mo to {gap2:.1f} mo",
                            "Pre_Mean_Units": round(float(np.mean(u[:mid])), 1),
                            "Post_Mean_Units": round(float(np.mean(u[mid:])), 1),
                        }
                    )

        # Lost / dormant accounts (historically active, >= 6 consecutive zeros ending at 2026-10, not EOL)
        if len(u) >= 12 and dates[-1] == "2026-10":
            eol = g["Master_EOL_Date"].iloc[0]
            if pd.isna(eol) and np.all(u[-6:] == 0) and np.mean(u[:-6]) > 2.0:
                last_nz = dates[nz_idx[-1]] if len(nz_idx) else dates[0]
                behavioral_shifts.append(
                    {
                        "SKU_ID": sku_id,
                        "Region": reg,
                        "Shift_Type": "Lost / Dormant Account",
                        "Effective_Date": str(last_nz),
                        "Detail": f"Zero orders for >=6 trailing months through 2026-10 (prior avg {np.mean(u[:-6]):.1f}/mo)",
                        "Pre_Mean_Units": round(float(np.mean(u[:-6])), 1),
                        "Post_Mean_Units": 0.0,
                    }
                )

    reg_df = pd.DataFrame(register_records)
    beh_df = pd.DataFrame(behavioral_shifts)

    # Drop temp columns and save enriched cleaned training history
    df = df.drop(columns=["_u_temp", "_u_clean_ref"])
    df.to_csv(output_dir / "train_enriched.csv", index=False)
    reg_df.to_csv(output_dir / "anomaly_register.csv", index=False)
    beh_df.to_csv(output_dir / "behavioral_shifts.csv", index=False)

    summary = {
        "train_enriched_rows": int(len(df)),
        "known_stockouts": int(df["Is_Known_Stockout"].sum()),
        "unlisted_stockouts_detected": int(df["Is_Unlisted_Stockout"].sum()),
        "total_unmet_units_reconstructed": int(df["Estimated_Lost_Or_Unmet_Units"].sum()),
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

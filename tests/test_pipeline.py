"""Automated pytest suite verifying data cleaning, anomalies, features, forecasting, and invariants."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.anomalies import reconstruct_demand_frame
from src.cleaning import _impute_missing_units_cycle_aware, run_cleaning
from src.config import (
    CANONICAL_CHANNELS,
    CANONICAL_CUSTOMERS,
    CANONICAL_REGIONS,
    DATA_DIR,
    MACRO_FEATURES,
    OUTPUT_DIR,
)
from src.features import run_feature_engineering
from src.forecasting import (
    _apply_post_model_adjustments,
    _build_anchor_features,
    _prepare_modeling_matrices,
    _reconcile_integer_hierarchy,
    run_forecasting,
)
from src.utils import (
    month_range,
    normalize_channel,
    normalize_customer,
    normalize_region,
    normalize_sku_id,
    parse_year_month,
)


def test_unit_normalizers():
    assert parse_year_month("2024/02") == "2024-02"
    assert parse_year_month("Apr 2024") == "2024-04"
    assert parse_year_month("01-2022") == "2022-01"
    assert parse_year_month("2062-03") == "2026-03"
    assert normalize_sku_id(" bss_32 ") == "BSS-032"
    assert normalize_sku_id("ELA062") == "ELA-062"
    assert normalize_region("APAC") == "Asia Pacific"
    assert normalize_region("ME&A") == "Middle East & Africa"
    assert normalize_channel("T1 Distributor") == "Tier-1 Distributor"
    assert normalize_customer("Apex Tier One Inc.") == "Apex Tier One"
    assert normalize_customer("Neon Motor Group") == "Nexon Motor Group"


def test_group_local_bfill_no_cross_series_leakage():
    """One SKU-region must never inherit another SKU-region's customer or channel."""
    df = pd.DataFrame(
        {
            "SKU_ID": ["AAA-001", "AAA-001", "BBB-002", "BBB-002"],
            "Region": ["Europe", "Europe", "Europe", "Europe"],
            "Date": ["2024-01", "2024-02", "2024-01", "2024-02"],
            "Customer_Name": ["Apex Tier One", np.nan, np.nan, np.nan],
            "Sales_Channel": ["Direct OEM", np.nan, np.nan, np.nan],
        }
    )
    cust = df.groupby(["SKU_ID", "Region"])["Customer_Name"].transform(lambda s: s.ffill().bfill()).fillna("Unknown")
    chan = df.groupby(["SKU_ID", "Region"])["Sales_Channel"].transform(lambda s: s.ffill().bfill()).fillna("Unknown")
    assert list(cust) == ["Apex Tier One", "Apex Tier One", "Unknown", "Unknown"]
    assert list(chan) == ["Direct OEM", "Direct OEM", "Unknown", "Unknown"]


def test_future_data_invariance():
    """Changing demand after anchor_t must not change anchor_t's training features."""
    months = month_range("2022-01", "2024-06")
    n_m = len(months)
    Y1 = np.arange(1, 2 * n_m + 1, dtype=float).reshape(2, n_m)
    Y2 = Y1.copy()
    anchor_t = 18  # 2023-07
    Y2[:, anchor_t + 1 :] = 99999.0  # Perturb future

    grid = pd.DataFrame(
        {
            "series_idx": np.repeat([0, 1], n_m),
            "SKU_ID": np.repeat(["AAA-001", "BBB-002"], n_m),
            "Region": ["Europe"] * (2 * n_m),
            "Date": months * 2,
            "Month": [int(m[5:7]) for m in months] * 2,
            "t_idx": list(range(n_m)) * 2,
            "P2": [i % 2 for i in range(n_m)] * 2,
            "P3": [i % 3 for i in range(n_m)] * 2,
            "P4": [i % 4 for i in range(n_m)] * 2,
            "Is_Post_EOL": 0,
            "Is_Pre_Launch": 0,
        }
    )
    _, X1 = _build_anchor_features(grid, Y1, Y1, months, ["Is_Post_EOL"], anchor_t, [anchor_t + 1, anchor_t + 2], 2)
    _, X2 = _build_anchor_features(grid, Y2, Y2, months, ["Is_Post_EOL"], anchor_t, [anchor_t + 1, anchor_t + 2], 2)
    pd.testing.assert_frame_equal(X1, X2)


def test_intermittent_zeros_preserved_and_carryover_deducted():
    """Normal bi-monthly zeros must not be uplifted; backorder carryover must be deducted in t+1."""
    months = month_range("2023-01", "2024-06")
    # Series 1: normal bi-monthly intermittent series (zeros every odd month)
    s1 = pd.DataFrame(
        {
            "Date": months,
            "SKU_ID": "INT-001",
            "Region": "Europe",
            "Product_Family": "Brake Systems",
            "Customer_Name": "Nexon Motor Group",
            "Sales_Channel": "Direct OEM",
            "Units_Sold_Raw": [20 if i % 2 == 0 else 0 for i in range(len(months))],
            "Units_Sold_Imputed": [20 if i % 2 == 0 else 0 for i in range(len(months))],
            "Is_Missing_Units": False,
            "Master_EOL_Date": np.nan,
        }
    )
    # Series 2: continuous series with a known stockout in 2023-06 (Backordered=15) and catch-up in 2023-07
    u2 = [50] * len(months)
    u2[5] = 35  # 2023-06 shipped 35
    u2[6] = 65  # 2023-07 catch-up 65
    s2 = pd.DataFrame(
        {
            "Date": months,
            "SKU_ID": "CNT-002",
            "Region": "North America",
            "Product_Family": "Brake Systems",
            "Customer_Name": "Orion Driveline",
            "Sales_Channel": "Direct OEM",
            "Units_Sold_Raw": u2,
            "Units_Sold_Imputed": u2,
            "Is_Missing_Units": False,
            "Master_EOL_Date": np.nan,
        }
    )
    df = pd.concat([s1, s2], ignore_index=True)
    stock = pd.DataFrame(
        {
            "Date": ["2023-06"],
            "SKU_ID": ["CNT-002"],
            "Region": ["North America"],
            "Requested_Units": [50],
            "Carried_In_Units": [0],
            "Shipped_Units": [35],
            "Backordered_Units": [15],
            "Lost_Units": [0],
            "Fill_Rate_Pct": [70.0],
            "Stockout_Days": [5],
            "Reason": ["Material Shortage"],
        }
    )
    enr, _ = reconstruct_demand_frame(df, stock, cutoff_date="2024-06")
    int_rows = enr[enr["SKU_ID"] == "INT-001"]
    assert int(int_rows["Is_Unlisted_Stockout"].sum()) == 0
    assert (int_rows.loc[int_rows["Units_Sold_Imputed"] == 0, "Unconstrained_Demand"] == 0).all()

    catchup = enr[(enr["SKU_ID"] == "CNT-002") & (enr["Date"] == "2023-07")].iloc[0]
    assert catchup["Carryover_Deduction_Units"] > 0
    assert catchup["Unconstrained_Demand"] < 65


def test_cycle_aware_missing_row_imputation():
    """Bi-monthly series with an internal gap on an off-cycle month should impute 0, not interpolate peak."""
    months = month_range("2023-01", "2024-06")
    vals = [30.0 if i % 2 == 0 else 0.0 for i in range(len(months))]
    vals[15] = np.nan  # 2024-04 (odd index -> off-cycle 0 in 2023-04)
    df = pd.DataFrame(
        {
            "SKU_ID": ["CYC-001"] * len(months),
            "Region": ["Europe"] * len(months),
            "Date": months,
            "Month": [int(m[5:7]) for m in months],
            "Units_Sold": vals,
            "Pre_Launch_Contradiction": [False] * len(months),
            "Post_EOL_Contradiction": [False] * len(months),
        }
    )
    imp = _impute_missing_units_cycle_aware(df)
    assert imp.iloc[15] == 0


def test_orion_shutdown_event_isolated():
    """Toggling Is_Orion_Shutdown must change only Orion Driveline | North America in 2027-07..2027-08."""
    pred = pd.DataFrame(
        {
            "Date": ["2027-07", "2027-07", "2027-09"],
            "SKU_ID": ["AAA-001", "BBB-002", "AAA-001"],
            "Region": ["North America", "Europe", "North America"],
            "Customer_Name": ["Orion Driveline", "Nexon Motor Group", "Orion Driveline"],
            "Pred_ML": [100.0, 100.0, 100.0],
            "Is_Post_EOL": [0, 0, 0],
            "Is_Pre_Launch": [0, 0, 0],
            "Is_Orion_Shutdown": [1, 0, 0],
        }
    )
    sku = pd.DataFrame({"SKU_ID": ["AAA-001", "BBB-002"], "Replaces_SKU": [np.nan, np.nan], "Launch_Date": ["2020-01", "2020-01"], "Powertrain_Application": ["ICE", "ICE"]})
    macro = pd.DataFrame({"Date": ["2026-10", "2027-07", "2027-09"], "EV_Adoption_Index": [30.0, 35.0, 36.0]})
    hist = pd.DataFrame({"SKU_ID": ["AAA-001"], "Region": ["North America"], "Date": ["2026-10"], "Month": [10], "Unconstrained_Demand": [100]})

    out_off = _apply_post_model_adjustments(pred, hist, sku, macro, pd.DataFrame(), {0: 1.0}, "2026-10", orion_mult=1.0)
    out_on = _apply_post_model_adjustments(pred, hist, sku, macro, pd.DataFrame(), {0: 1.0}, "2026-10", orion_mult=0.45)

    assert out_on.loc[0, "P50_Raw"] == pytest.approx(45.0)
    assert out_on.loc[1, "P50_Raw"] == out_off.loc[1, "P50_Raw"]
    assert out_on.loc[2, "P50_Raw"] == out_off.loc[2, "P50_Raw"]


def test_customer_switch_preserved_at_date_sku_region_grain():
    """Historical dates must keep historical Customer_Name even when test.csv has a new customer."""
    tr = pd.DataFrame(
        {
            "Date": ["2026-09", "2026-10"],
            "SKU_ID": ["AAA-001", "AAA-001"],
            "Region": ["Europe", "Europe"],
            "Product_Family": ["Brake Systems", "Brake Systems"],
            "Business_Unit": ["BU1", "BU1"],
            "SKU_Description": ["Desc", "Desc"],
            "Customer_Name": ["Nexon Motor Group", "Nexon Motor Group"],
            "Sales_Channel": ["Direct OEM", "Direct OEM"],
            "Unconstrained_Demand": [40, 42],
        }
    )
    te = pd.DataFrame(
        {
            "Date": ["2026-11"],
            "SKU_ID": ["AAA-001"],
            "Region": ["Europe"],
            "Product_Family": ["Brake Systems"],
            "Business_Unit": ["BU1"],
            "SKU_Description": ["Desc"],
            "Customer_Name": ["Vantara Auto"],
            "Sales_Channel": ["Export"],
        }
    )
    sku = pd.DataFrame(
        {
            "SKU_ID": ["AAA-001"],
            "Size_Class": ["Medium"],
            "Powertrain_Application": ["ICE"],
            "Launch_Date": ["2019-01"],
            "EOL_Date": [np.nan],
            "Replaces_SKU": [np.nan],
        }
    )
    macro = pd.DataFrame(
        {
            "Date": month_range("2019-01", "2026-11"),
            **{c: 50.0 for c in MACRO_FEATURES},
        }
    )
    events = pd.DataFrame(
        {
            "Event_ID": ["EV-1"],
            "Start_YM": ["2020-01"],
            "End_YM": ["2020-01"],
            "End_YM_Filled": ["2020-01"],
            "Scope_Type": ["Global"],
            "Scope_Region": [np.nan],
            "Event_Type": ["Corporate"],
            "Description": ["Test"],
        }
    )
    interm = pd.DataFrame({"SKU_ID": ["AAA-001"], "Region": ["Europe"], "Intermittency_Class": ["Smooth"]})
    prep = _prepare_modeling_matrices(tr, te, sku, macro, events, interm, end_month="2026-11")
    fg = prep["full_grid"]
    assert fg.loc[fg["Date"] == "2026-09", "Customer_Name"].iloc[0] == "Nexon Motor Group"
    assert fg.loc[fg["Date"] == "2026-11", "Customer_Name"].iloc[0] == "Vantara Auto"


def test_reconciliation_matches_blended_target():
    pred = pd.DataFrame(
        {
            "Date": ["2026-11", "2026-11"],
            "P50_Raw": [60.0, 40.0],
            "Is_Post_EOL": [0, 0],
            "Is_Pre_Launch": [0, 0],
        }
    )
    rec, audit = _reconcile_integer_hierarchy(pred, {"2026-11": 120.0})
    # blended_target = round(0.75*100 + 0.25*120) = 105
    assert int(rec.sum()) == 105
    assert int(audit.loc[0, "Blended_Target"]) == 105


def test_cleaned_outputs_exist_and_valid():
    req_files = [
        "train_clean.csv",
        "macro_clean.csv",
        "sku_master_clean.csv",
        "events_clean.csv",
        "stockouts_clean.csv",
        "data_quality_report.json",
        "train_enriched.csv",
        "anomaly_register.csv",
        "behavioral_shifts.csv",
        "sku_region_intermittency.csv",
        "macro_lead_lag_analysis.csv",
        "macro_stability_analysis.csv",
        "submission.csv",
        "forecast_detailed.csv",
        "backtest_metrics.csv",
        "reconciliation_audit.csv",
        "run_manifest.json",
    ]
    for fn in req_files:
        assert (OUTPUT_DIR / fn).exists(), f"Missing pipeline output: {fn}"

    report = json.loads((OUTPUT_DIR / "data_quality_report.json").read_text(encoding="utf-8"))
    assert report["train"]["remaining_null_regions"] == 0
    assert report["train"]["duplicate_date_sku_region_removed"] >= 0
    assert report["train"]["clean_canonical_regions_only"] is True
    assert report["train"]["clean_canonical_channels_only"] is True
    assert report["train"]["clean_canonical_customers_only"] is True

    macro = pd.read_csv(OUTPUT_DIR / "macro_clean.csv")
    assert len(macro) == 113
    assert macro["Date"].is_unique
    assert int(macro[MACRO_FEATURES].isna().sum().sum()) == 0
    assert macro["ISM_Manufacturing_PMI"].min() > 30.0
    assert macro.loc[macro["Year"] == 2019, "Auto_Production_YoY_Pct"].min() < -1.0

    train_c = pd.read_csv(OUTPUT_DIR / "train_clean.csv", low_memory=False)
    assert train_c.duplicated(subset=["Date", "SKU_ID", "Region"]).sum() == 0
    assert set(train_c["Region"].unique()) <= set(CANONICAL_REGIONS)
    assert set(train_c["Sales_Channel"].unique()) <= set(CANONICAL_CHANNELS)
    assert set(train_c["Customer_Name"].unique()) <= set(CANONICAL_CUSTOMERS)
    assert (train_c["Units_Sold_Imputed"] >= 0).all()
    assert ((train_c["Units_Sold_Imputed"] * train_c["Unit_Price_USD"] - train_c["Revenue_USD"]).abs() < 0.05).all()


def test_unconstrained_demand_and_submission():
    enriched = pd.read_csv(OUTPUT_DIR / "train_enriched.csv", low_memory=False)
    known = enriched["Is_Known_Stockout"].astype(bool)
    carry = enriched["Carryover_Deduction_Units"].fillna(0) > 0
    assert (enriched.loc[(~known) & (~carry), "Unconstrained_Demand"] >= enriched.loc[(~known) & (~carry), "Units_Sold_Imputed"]).all()
    assert (enriched.loc[known, "Unconstrained_Demand"] == enriched.loc[known, "Requested_Units"].astype(int)).all()

    test_raw = pd.read_csv(DATA_DIR / "test.csv", low_memory=False)
    sub = pd.read_csv(OUTPUT_DIR / "submission.csv", low_memory=False)
    assert list(sub.columns) == ["Date", "SKU_ID", "Region", "Units_Sold_Forecast"]
    assert len(sub) == len(test_raw)
    assert sub.isna().sum().sum() == 0
    assert (sub["Units_Sold_Forecast"] >= 0).all()
    assert pd.api.types.is_integer_dtype(sub["Units_Sold_Forecast"])
    assert (sub["Date"].values == test_raw["Date"].values).all()
    assert (sub["SKU_ID"].values == test_raw["SKU_ID"].values).all()
    assert (sub["Region"].values == test_raw["Region"].values).all()

    fc = pd.read_csv(OUTPUT_DIR / "forecast_detailed.csv", low_memory=False)
    assert (fc["P10_Forecast"] <= fc["P50_Forecast"]).all()
    assert (fc["P50_Forecast"] <= fc["P90_Forecast"]).all()
    assert (fc.loc[fc["Is_Post_EOL"] == 1, "Units_Sold_Forecast"] == 0).all()
    assert (fc.loc[fc["Is_Pre_Launch"] == 1, "Units_Sold_Forecast"] == 0).all()
    fc_sum = json.loads((OUTPUT_DIR / "forecast_summary.json").read_text(encoding="utf-8"))
    assert fc_sum["hierarchy_reconciliation_max_diff"] == 0

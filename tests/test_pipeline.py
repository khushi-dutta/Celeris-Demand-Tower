"""Automated pytest suite verifying data cleaning, anomalies, features, and forecasting outputs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import (
    CANONICAL_CHANNELS,
    CANONICAL_CUSTOMERS,
    CANONICAL_REGIONS,
    DATA_DIR,
    MACRO_FEATURES,
    OUTPUT_DIR,
)
from src.utils import normalize_channel, normalize_customer, normalize_region, normalize_sku_id, parse_year_month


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
    assert (enriched.loc[~known, "Unconstrained_Demand"] >= enriched.loc[~known, "Units_Sold_Imputed"]).all()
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
    # Business rule 5: post-EOL and pre-launch must be 0
    assert (fc.loc[fc["Is_Post_EOL"] == 1, "Units_Sold_Forecast"] == 0).all()
    assert (fc.loc[fc["Is_Pre_Launch"] == 1, "Units_Sold_Forecast"] == 0).all()
    # Hierarchical reconciliation check
    fc_sum = json.loads((OUTPUT_DIR / "forecast_summary.json").read_text(encoding="utf-8"))
    assert fc_sum["hierarchy_reconciliation_max_diff"] == 0

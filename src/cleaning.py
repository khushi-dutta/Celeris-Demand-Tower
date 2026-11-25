"""Workstream 1: End-to-end data cleaning and machine-readable quality reporting."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import (
    CANONICAL_CHANNELS,
    CANONICAL_CUSTOMERS,
    CANONICAL_REGIONS,
    DATA_DIR,
    MACRO_FEATURES,
    OUTPUT_DIR,
    TRAIN_END,
    TRAIN_START,
)
from .utils import (
    map_unique,
    month_range,
    normalize_channel,
    normalize_customer,
    normalize_region,
    normalize_sku_id,
    parse_year_month,
)


def clean_macro_indicators(data_dir: Path = DATA_DIR) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean macro_indicators.csv: deduplicate, fix scale/decimal errors, interpolate nulls."""
    raw = pd.read_csv(data_dir / "macro_indicators.csv", low_memory=False)
    issues: dict[str, Any] = {
        "raw_rows": int(len(raw)),
        "raw_nulls": {k: int(v) for k, v in raw.isnull().sum().items() if v > 0},
        "duplicate_dates": int(raw["Date"].duplicated().sum()),
        "scale_errors_fixed": {},
        "decimal_shift_errors_fixed": {},
    }

    df = raw.copy()
    df["Date"] = df["Date"].map(parse_year_month)
    df["Year"] = df["Date"].str[:4].astype(int)
    df["Month"] = df["Date"].str[5:7].astype(int)

    # Deduplicate 2022-06 by averaging duplicate records for the same Date
    dup_dates = df[df["Date"].duplicated(keep=False)]["Date"].unique().tolist()
    issues["duplicate_date_values"] = dup_dates
    df = df.groupby(["Date", "Year", "Month"], as_index=False)[MACRO_FEATURES].mean()
    df = df.sort_values("Date").reset_index(drop=True)

    # Fix Auto_Production_YoY_Pct decimal representation in 2019 (values stored as -0.015 instead of -1.5)
    mask_2019 = df["Year"] == 2019
    issues["scale_errors_fixed"]["Auto_Production_YoY_Pct_2019_x100"] = int(mask_2019.sum())
    df.loc[mask_2019, "Auto_Production_YoY_Pct"] = (
        df.loc[mask_2019, "Auto_Production_YoY_Pct"] * 100.0
    ).round(3)

    # Fix ISM_Manufacturing_PMI decimal shift (e.g. 4.79 -> 47.90 where PMI < 15)
    pmi_bad = df["ISM_Manufacturing_PMI"] < 15.0
    if pmi_bad.any():
        issues["decimal_shift_errors_fixed"]["ISM_Manufacturing_PMI_x10"] = (
            df.loc[pmi_bad, ["Date", "ISM_Manufacturing_PMI"]].to_dict(orient="records")
        )
        df.loc[pmi_bad, "ISM_Manufacturing_PMI"] = (
            df.loc[pmi_bad, "ISM_Manufacturing_PMI"] * 10.0
        ).round(2)

    # Interpolate isolated missing values smoothly
    interpolated_cells = 0
    for col in MACRO_FEATURES:
        n_na = int(df[col].isna().sum())
        if n_na > 0:
            interpolated_cells += n_na
            df[col] = df[col].interpolate(method="linear").bfill().ffill().round(3)
    issues["interpolated_cells"] = interpolated_cells
    issues["clean_rows"] = int(len(df))
    issues["clean_nulls"] = int(df.isnull().sum().sum())
    return df, issues


def clean_sku_master(data_dir: Path = DATA_DIR) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Standardize sku_master.csv dates and labels."""
    raw = pd.read_csv(data_dir / "sku_master.csv", low_memory=False)
    df = raw.copy()
    df["SKU_ID"] = df["SKU_ID"].map(normalize_sku_id)
    df["Launch_Date"] = df["Launch_Date"].map(parse_year_month)
    df["EOL_Date"] = df["EOL_Date"].map(lambda x: parse_year_month(x) if pd.notna(x) else np.nan)
    df["Replaces_SKU"] = df["Replaces_SKU"].map(
        lambda x: normalize_sku_id(x) if pd.notna(x) else np.nan
    )
    report = {
        "raw_rows": int(len(raw)),
        "clean_rows": int(len(df)),
        "unique_skus": int(df["SKU_ID"].nunique()),
        "lifecycle_counts": {str(k): int(v) for k, v in df["Lifecycle_Status"].value_counts().items()},
        "replacement_links": int(df["Replaces_SKU"].notna().sum()),
    }
    return df, report


def clean_events_calendar(data_dir: Path = DATA_DIR) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Standardize events_calendar.csv dates and scope fields."""
    raw = pd.read_csv(data_dir / "events_calendar.csv", low_memory=False)
    df = raw.copy()
    df["Start_YM"] = df["Start_Date"].map(parse_year_month)
    df["End_YM"] = df["End_Date"].map(lambda x: parse_year_month(x) if pd.notna(x) else np.nan)
    df["Is_Open_Ended"] = df["End_Date"].isna()
    df["End_YM_Filled"] = df["End_YM"].fillna("2028-05")
    # Parse Customer | Region compound Scope_Value
    df["Scope_Customer"] = np.where(
        df["Scope_Type"] == "Customer",
        df["Scope_Value"].astype(str).str.split("|").str[0].str.strip().map(normalize_customer),
        np.nan,
    )
    df["Scope_Region"] = np.where(
        df["Scope_Type"] == "Customer",
        df["Scope_Value"].astype(str).str.split("|").str[1].str.strip().map(normalize_region),
        np.where(df["Scope_Type"] == "Region", df["Scope_Value"].map(normalize_region), np.nan),
    )
    report = {
        "raw_rows": int(len(raw)),
        "clean_rows": int(len(df)),
        "open_ended_events": int(df["Is_Open_Ended"].sum()),
        "events_in_forecast_window": int((df["End_YM_Filled"] >= "2026-11").sum()),
    }
    return df, report


def clean_inventory_stockouts(
    data_dir: Path = DATA_DIR,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Standardize inventory_stockouts.csv keys and verify supply-constraint math."""
    raw = pd.read_csv(data_dir / "inventory_stockouts.csv", low_memory=False)
    df = raw.copy()
    df["Date"] = df["Date"].map(parse_year_month)
    df["SKU_ID"] = df["SKU_ID"].map(normalize_sku_id)
    df["Region"] = df["Region"].map(normalize_region)
    math_err = (
        df["Requested_Units"]
        + df["Carried_In_Units"]
        - df["Shipped_Units"]
        - df["Backordered_Units"]
        - df["Lost_Units"]
    ).abs()
    report = {
        "raw_rows": int(len(raw)),
        "clean_rows": int(len(df)),
        "balance_equation_max_error": float(math_err.max()),
        "total_lost_units": int(df["Lost_Units"].sum()),
        "total_backordered_units": int(df["Backordered_Units"].sum()),
        "reasons": {str(k): int(v) for k, v in df["Reason"].value_counts().items()},
    }
    return df, report


def _compute_canonical_prices(df: pd.DataFrame) -> pd.Series:
    """Compute exact canonical USD price per (SKU_ID, Year, is_surcharge_period)."""
    is_sur = df["Date"].between("2022-07", "2022-12")
    pos = df.loc[df["Unit_Price_USD"] > 0, ["SKU_ID", "Year", "Unit_Price_USD"]].copy()
    pos["_is_sur"] = is_sur.loc[pos.index]
    pos["_p"] = pos["Unit_Price_USD"].round(2)

    # Vectorized mode via value counts
    counts = (
        pos.groupby(["SKU_ID", "Year", "_is_sur", "_p"], sort=False)
        .size()
        .reset_index(name="n")
        .sort_values("n", ascending=False)
        .drop_duplicates(subset=["SKU_ID", "Year", "_is_sur"])
    )
    canon_map = counts.set_index(["SKU_ID", "Year", "_is_sur"])["_p"]
    idx = pd.MultiIndex.from_arrays([df["SKU_ID"], df["Year"], is_sur])
    prices = pd.Series(idx.map(canon_map), index=df.index, dtype=float)
    if prices.isna().any():
        yr_counts = (
            pos.groupby(["SKU_ID", "Year", "_p"], sort=False)
            .size()
            .reset_index(name="n")
            .sort_values("n", ascending=False)
            .drop_duplicates(subset=["SKU_ID", "Year"])
        )
        yr_map = yr_counts.set_index(["SKU_ID", "Year"])["_p"]
        idx_yr = pd.MultiIndex.from_arrays([df["SKU_ID"], df["Year"]])
        prices = prices.fillna(pd.Series(idx_yr.map(yr_map), index=df.index, dtype=float))
    return prices


def _parse_units_series(s: pd.Series) -> tuple[pd.Series, dict[str, int]]:
    """Parse raw Units_Sold strings (commas, dashes, negatives) into numeric floats."""
    raw_str = s.astype(str).str.strip()
    comma_count = int((s.notna() & raw_str.str.contains(",", regex=False)).sum())
    dash_count = int((s.notna() & (raw_str == "-")).sum())
    cleaned = raw_str.str.replace(",", "", regex=False).replace({"-": np.nan, "nan": np.nan, "None": np.nan})
    num = pd.to_numeric(cleaned, errors="coerce")
    neg_count = int((num < 0).sum())
    stats = {
        "comma_formatted_units": comma_count,
        "dash_placeholder_units": dash_count,
        "negative_units": neg_count,
    }
    return num, stats


def clean_train_data(
    sku_df: pd.DataFrame,
    test_df: pd.DataFrame,
    data_dir: Path = DATA_DIR,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean train.csv with full schema, label, deduplication, price, and units reconciliation."""
    raw = pd.read_csv(data_dir / "train.csv", low_memory=False)
    issues: dict[str, Any] = {
        "raw_rows": int(len(raw)),
        "raw_nulls": {k: int(v) for k, v in raw.isnull().sum().items() if v > 0},
    }

    df = raw.copy()

    # 1. Standardize Date (authoritative) and recompute Year / Month
    raw_date_bad_fmt = int((~df["Date"].astype(str).str.match(r"^\d{4}-\d{2}$")).sum())
    df["Date"] = map_unique(df["Date"], parse_year_month)
    transposed_2062 = int(raw["Date"].astype(str).str.startswith("2062-").sum())
    parsed_year = df["Date"].str[:4].astype(int)
    parsed_month = df["Date"].str[5:7].astype(int)
    ym_mismatch = int(((df["Year"] != parsed_year) | (df["Month"] != parsed_month)).sum())
    df["Year"] = parsed_year
    df["Month"] = parsed_month
    issues["bad_date_formats_fixed"] = raw_date_bad_fmt
    issues["transposed_year_2062_to_2026_fixed"] = transposed_2062
    issues["year_month_disagreements_fixed"] = ym_mismatch

    # 2. Standardize SKU_ID and backfill master attributes
    sku_norm = map_unique(df["SKU_ID"], normalize_sku_id)
    issues["sku_id_format_fixed"] = int((df["SKU_ID"] != sku_norm).sum())
    df["SKU_ID"] = sku_norm

    sku_lookup = sku_df.set_index("SKU_ID")
    pf_nulls = int(df["Product_Family"].isna().sum())
    desc_nulls = int(df["SKU_Description"].isna().sum())
    df["Product_Family"] = df["SKU_ID"].map(sku_lookup["Product_Family"])
    df["Business_Unit"] = df["SKU_ID"].map(sku_lookup["Business_Unit"])
    df["SKU_Description"] = df["SKU_ID"].map(sku_lookup["SKU_Description"])
    issues["product_family_backfilled"] = pf_nulls
    issues["sku_description_backfilled"] = desc_nulls

    # 3. Standardize Sales_Channel, Customer_Name, Region
    raw_ch = df["Sales_Channel"].copy()
    df["Sales_Channel"] = map_unique(df["Sales_Channel"], normalize_channel)
    issues["sales_channel_standardized"] = int((raw_ch != df["Sales_Channel"]).sum())

    raw_cust = df["Customer_Name"].copy()
    df["Customer_Name"] = map_unique(df["Customer_Name"], normalize_customer)
    issues["customer_name_standardized"] = int((raw_cust != df["Customer_Name"]).sum())

    raw_reg = df["Region"].copy()
    df["Region"] = map_unique(df["Region"], normalize_region)
    issues["region_standardized"] = int((raw_reg.notna() & (raw_reg != df["Region"])).sum())

    # 4. Deduplicate Record_ID keeping latest Load_Timestamp (Rule 2)
    dup_rec_ids = int(df["Record_ID"].duplicated().sum())
    df = df.sort_values("Load_Timestamp").drop_duplicates(subset=["Record_ID"], keep="last").copy()
    df = df.sort_values(["Date", "SKU_ID", "Region"], na_position="last").reset_index(drop=True)
    issues["duplicate_record_ids_removed"] = dup_rec_ids

    # 5. Impute missing Region using deterministic key deduction
    # For each (Date, SKU_ID) with missing Region, find which region from SKU's active regions is absent
    sku_all_regs = (
        df.dropna(subset=["Region"])
        .groupby("SKU_ID")["Region"]
        .apply(set)
        .to_dict()
    )
    # Also incorporate test.csv regions per (SKU_ID, Customer_Name)
    test_sc_reg = (
        test_df.groupby(["SKU_ID", "Customer_Name"])["Region"]
        .agg(lambda s: s.iloc[0] if s.nunique() == 1 else np.nan)
        .to_dict()
    )
    train_sc_reg = (
        df.dropna(subset=["Region"])
        .groupby(["SKU_ID", "Customer_Name"])["Region"]
        .agg(lambda s: s.iloc[0] if s.nunique() == 1 else np.nan)
        .to_dict()
    )
    present_ds_regs = (
        df.dropna(subset=["Region"])
        .groupby(["Date", "SKU_ID"])["Region"]
        .apply(set)
        .to_dict()
    )
    # First date each SKU appears in MEA (opened 2022-01) or globally
    sku_first_reg_date = (
        df.dropna(subset=["Region"])
        .groupby(["SKU_ID", "Region"])["Date"]
        .min()
        .to_dict()
    )

    cust_regs_map = (
        df.dropna(subset=["Region"])
        .groupby("Customer_Name")["Region"]
        .apply(set)
        .to_dict()
    )
    null_reg_idx = df.index[df["Region"].isna()]
    imputed_region_count = 0
    for idx in null_reg_idx:
        d = df.at[idx, "Date"]
        s = df.at[idx, "SKU_ID"]
        c = df.at[idx, "Customer_Name"]
        active_regs = {
            r for r in sku_all_regs.get(s, set())
            if (r != "Middle East & Africa" or d >= "2022-01")
        }
        present = present_ds_regs.get((d, s), set())
        missing = active_regs - present
        chosen = None
        if len(missing) == 1:
            chosen = next(iter(missing))
        elif (s, c) in test_sc_reg and pd.notna(test_sc_reg[(s, c)]) and test_sc_reg[(s, c)] not in present:
            chosen = test_sc_reg[(s, c)]
        elif (s, c) in train_sc_reg and pd.notna(train_sc_reg[(s, c)]) and train_sc_reg[(s, c)] not in present:
            chosen = train_sc_reg[(s, c)]
        elif len(missing) > 1:
            # Disambiguate using customer's valid regions
            cust_regs = cust_regs_map.get(c, set())
            cand = missing & cust_regs
            if len(cand) == 1:
                chosen = next(iter(cand))
            elif len(cand) > 1:
                chosen = sorted(cand)[0]
            else:
                chosen = sorted(missing)[0]
        else:
            # Fallback to canonical regions not yet present for (Date, SKU)
            cand_all = [r for r in CANONICAL_REGIONS if (r != "Middle East & Africa" or d >= "2022-01") and r not in present]
            cust_regs = cust_regs_map.get(c, set())
            cand_cust = [r for r in cand_all if r in cust_regs]
            chosen = cand_cust[0] if cand_cust else (cand_all[0] if cand_all else CANONICAL_REGIONS[0])
        if chosen is not None:
            df.at[idx, "Region"] = chosen
            present_ds_regs.setdefault((d, s), set()).add(chosen)
            imputed_region_count += 1
    issues["missing_regions_imputed"] = imputed_region_count
    issues["remaining_null_regions"] = int(df["Region"].isna().sum())

    # Check if any duplicate (Date, SKU_ID, Region) remains after region imputation
    dup_keys = int(df.duplicated(subset=["Date", "SKU_ID", "Region"]).sum())
    if dup_keys > 0:
        df = df.sort_values("Load_Timestamp").drop_duplicates(
            subset=["Date", "SKU_ID", "Region"], keep="last"
        )
    issues["duplicate_date_sku_region_removed"] = dup_keys

    # 6. Parse Units_Sold & fix sign-flips
    u_num, u_stats = _parse_units_series(df["Units_Sold"])
    issues.update(u_stats)

    # Negative units with matching negative Revenue are sign-flip errors
    neg_mask = u_num < 0
    df["Units_Raw_Parsed"] = u_num
    u_abs = u_num.abs()

    # 7. Canonical Price & Price Error Fixing (0.00, 100x cents, 10x, 0.89x EUR)
    df["Canonical_Price_USD"] = _compute_canonical_prices(df)
    p_raw = df["Unit_Price_USD"].astype(float)
    p_ratio = p_raw / df["Canonical_Price_USD"]

    price_zero_with_pos_units = int(((p_raw == 0) & (u_abs > 0)).sum())
    price_100x_cents = int((np.abs(p_ratio - 100.0) < 0.5).sum())
    price_10x = int((np.abs(p_ratio - 10.0) < 0.2).sum())
    price_eur_089 = int((np.abs(p_ratio - 0.89) < 0.02).sum())
    price_other_bad = int(
        ((p_raw > 0) & (np.abs(p_ratio - 1.0) > 0.02) & (np.abs(p_ratio - 100.0) >= 0.5)
         & (np.abs(p_ratio - 10.0) >= 0.2) & (np.abs(p_ratio - 0.89) >= 0.02)).sum()
    )

    df["Unit_Price_Raw"] = p_raw
    df["Unit_Price_USD"] = df["Canonical_Price_USD"].round(2)
    issues["price_fixes"] = {
        "zero_price_on_positive_units": price_zero_with_pos_units,
        "cents_100x_error": price_100x_cents,
        "decimal_10x_error": price_10x,
        "eur_currency_089x_error": price_eur_089,
        "other_price_outliers": price_other_bad,
    }

    # 8. Reconcile Units_Sold vs Revenue_USD / Canonical_Price_USD
    rev_raw = df["Revenue_USD"].astype(float)
    rev_abs = rev_raw.abs()
    canon_p = df["Unit_Price_USD"]
    rev_implied_u = rev_abs / canon_p
    rev_implied_round = np.round(rev_implied_u)
    rev_is_clean_int = rev_abs.notna() & (rev_abs > 0) & (np.abs(rev_implied_u - rev_implied_round) < 0.02)

    # Series baseline median to disambiguate whether Units_Sold or Revenue_USD had the 10x/100x error
    series_med = (
        u_abs.where(u_abs > 0)
        .groupby([df["SKU_ID"], df["Region"]])
        .transform("median")
        .fillna(1.0)
    )

    u_fixed = u_abs.copy()
    rec_na_from_rev = 0
    rec_na_zero_rev = 0
    rec_units_10x_100x = 0
    rec_rev_10x_100x = 0
    rec_rev_typo = 0

    # Case A: Units_Sold is NaN, Revenue > 0 -> recover from Revenue / Canonical_Price
    mask_na_rev_pos = u_fixed.isna() & rev_is_clean_int
    rec_na_from_rev = int(mask_na_rev_pos.sum())
    u_fixed.loc[mask_na_rev_pos] = rev_implied_round.loc[mask_na_rev_pos]

    # Case B: Units_Sold is NaN, Revenue == 0 -> zero order
    mask_na_rev_zero = u_fixed.isna() & (rev_raw == 0)
    rec_na_zero_rev = int(mask_na_rev_zero.sum())
    u_fixed.loc[mask_na_rev_zero] = 0.0

    # Case C: Both Units_Sold and Revenue exist, but disagree
    disagree = u_fixed.notna() & rev_abs.notna() & (np.abs(u_fixed * canon_p - rev_abs) > 0.5)
    # Subcase C1: Revenue implies clean integer units
    c1 = disagree & rev_is_clean_int
    ratio_u_to_rev = (u_fixed / rev_implied_round.replace(0, np.nan))
    # If u is ~10x or ~100x larger than rev_implied_u AND u is much closer to 10x/100x series median than rev_implied_u is
    u_is_scale_err = c1 & (
        ((np.abs(ratio_u_to_rev - 10.0) < 0.1) | (np.abs(ratio_u_to_rev - 100.0) < 0.5))
        & (np.abs(np.log1p(rev_implied_round) - np.log1p(series_med)) < np.abs(np.log1p(u_fixed) - np.log1p(series_med)))
    )
    rec_units_10x_100x = int(u_is_scale_err.sum())
    u_fixed.loc[u_is_scale_err] = rev_implied_round.loc[u_is_scale_err]

    # Subcase C2: u is closer to series median, so Revenue had 10x/0.1x/digit typo
    c2_rev_scale = c1 & ~u_is_scale_err & (
        (np.abs(ratio_u_to_rev - 0.1) < 0.02)
        | (np.abs(ratio_u_to_rev - 0.01) < 0.005)
        | (np.abs(ratio_u_to_rev - 10.0) < 0.1)
        | (np.abs(ratio_u_to_rev - 100.0) < 0.5)
    )
    rec_rev_10x_100x = int(c2_rev_scale.sum())
    rec_rev_typo = int((disagree & ~u_is_scale_err & ~c2_rev_scale).sum())

    # Note: Remaining ~380 rows where BOTH Units_Sold and Revenue_USD are NaN (2023-03..2023-05 Latin America ERP migration)
    erp_missing_mask = u_fixed.isna()
    issues["reconciliation"] = {
        "recovered_na_units_from_revenue": rec_na_from_rev,
        "recovered_na_units_zero_revenue": rec_na_zero_rev,
        "fixed_units_10x_100x_errors": rec_units_10x_100x,
        "fixed_revenue_10x_100x_errors": rec_rev_10x_100x,
        "fixed_revenue_digit_typos": rec_rev_typo,
        "remaining_missing_units_erp_migration": int(erp_missing_mask.sum()),
    }

    df["Units_Sold_Raw"] = df["Units_Raw_Parsed"]
    df["Units_Sold"] = u_fixed
    df["Is_Missing_Units"] = erp_missing_mask
    df["Was_Negative_Units"] = neg_mask
    df["Was_Unit_Scale_Fixed"] = u_is_scale_err
    df["Was_Recovered_From_Revenue"] = mask_na_rev_pos

    # 9. Expand internal missing rows (Rule 3: missing row != 0)
    # Check active span per (SKU_ID, Region) and insert explicit NaN rows for internal missing months
    all_months = month_range(TRAIN_START, TRAIN_END)
    m_to_idx = {m: i for i, m in enumerate(all_months)}
    meta_cols = (
        df.sort_values("Date")
        .groupby(["SKU_ID", "Region"], as_index=False)
        .agg(
            Product_Family=("Product_Family", "first"),
            Business_Unit=("Business_Unit", "first"),
            SKU_Description=("SKU_Description", "first"),
            Customer_Name=("Customer_Name", "last"),
            Sales_Channel=("Sales_Channel", "last"),
            first_date=("Date", "min"),
            last_date=("Date", "max"),
        )
    )
    # Build expected grid between first_date and last_date (and up to min(EOL, 2026-10) if active)
    sku_eol = sku_df.set_index("SKU_ID")["EOL_Date"].to_dict()
    expected_rows = []
    for row in meta_cols.itertuples(index=False):
        i0 = m_to_idx[row.first_date]
        eol = sku_eol.get(row.SKU_ID, np.nan)
        end_m = TRAIN_END if pd.isna(eol) else min(str(eol), TRAIN_END)
        i1 = max(m_to_idx[row.last_date], m_to_idx.get(end_m, m_to_idx[row.last_date]))
        for m in all_months[i0 : i1 + 1]:
            expected_rows.append((m, row.SKU_ID, row.Region))

    grid = pd.DataFrame(expected_rows, columns=["Date", "SKU_ID", "Region"])
    merged = grid.merge(df, on=["Date", "SKU_ID", "Region"], how="left")
    missing_row_mask = merged["Record_ID"].isna()
    issues["missing_internal_rows_inserted"] = int(missing_row_mask.sum())

    # Backfill static / latest metadata on inserted missing rows
    merged["Year"] = merged["Date"].str[:4].astype(int)
    merged["Month"] = merged["Date"].str[5:7].astype(int)
    merged["Is_Missing_Row"] = missing_row_mask
    merged["Is_Missing_Units"] = merged["Is_Missing_Units"].fillna(True).astype(bool)
    for bcol in ["Was_Negative_Units", "Was_Unit_Scale_Fixed", "Was_Recovered_From_Revenue"]:
        merged[bcol] = merged[bcol].fillna(False).astype(bool)
    for col in ["Product_Family", "Business_Unit", "SKU_Description"]:
        merged[col] = merged["SKU_ID"].map(sku_lookup[col])

    # Forward/backward fill Customer_Name, Sales_Channel, and Canonical_Price_USD within group
    merged = merged.sort_values(["SKU_ID", "Region", "Date"]).reset_index(drop=True)
    merged["Customer_Name"] = merged.groupby(["SKU_ID", "Region"])["Customer_Name"].ffill().bfill()
    merged["Sales_Channel"] = merged.groupby(["SKU_ID", "Region"])["Sales_Channel"].ffill().bfill()
    merged["Unit_Price_USD"] = _compute_canonical_prices(merged)

    # Impute missing Units_Sold (from ERP migration or missing rows) using local seasonal/median interpolation
    # Keep Is_Missing_Units flag so anomaly monitor & models know which points were imputed!
    grp_u = merged.groupby(["SKU_ID", "Region"])["Units_Sold"]
    u_interp = grp_u.transform(lambda s: s.interpolate(method="linear", limit_direction="both"))
    merged["Units_Sold_Imputed"] = np.round(u_interp).clip(lower=0).astype(int)
    merged["Revenue_USD"] = (merged["Units_Sold_Imputed"] * merged["Unit_Price_USD"]).round(2)

    # Flag pre-launch master-data contradictions (BSS-018)
    sku_launch = sku_df.set_index("SKU_ID")["Launch_Date"].to_dict()
    merged["Master_Launch_Date"] = merged["SKU_ID"].map(sku_launch)
    merged["Master_EOL_Date"] = merged["SKU_ID"].map(sku_eol)
    merged["Pre_Launch_Contradiction"] = merged["Date"] < merged["Master_Launch_Date"]
    merged["Post_EOL_Contradiction"] = merged["Master_EOL_Date"].notna() & (
        merged["Date"] > merged["Master_EOL_Date"]
    )

    issues["pre_launch_contradictions"] = int(merged["Pre_Launch_Contradiction"].sum())
    issues["post_eol_contradictions"] = int(merged["Post_EOL_Contradiction"].sum())
    issues["clean_rows"] = int(len(merged))
    issues["unique_date_sku_region"] = int(
        merged.drop_duplicates(subset=["Date", "SKU_ID", "Region"]).shape[0]
    )
    issues["clean_canonical_regions_only"] = bool(set(merged["Region"].unique()) <= set(CANONICAL_REGIONS))
    issues["clean_canonical_channels_only"] = bool(
        set(merged["Sales_Channel"].unique()) <= set(CANONICAL_CHANNELS)
    )
    issues["clean_canonical_customers_only"] = bool(
        set(merged["Customer_Name"].unique()) <= set(CANONICAL_CUSTOMERS)
    )
    return merged, issues


def run_cleaning(
    data_dir: Path = DATA_DIR,
    output_dir: Path = OUTPUT_DIR,
) -> dict[str, Any]:
    """Execute full cleaning across all input files and persist cleaned outputs & report."""
    output_dir.mkdir(parents=True, exist_ok=True)
    test_df = pd.read_csv(data_dir / "test.csv", low_memory=False)

    macro_df, macro_rep = clean_macro_indicators(data_dir)
    sku_df, sku_rep = clean_sku_master(data_dir)
    events_df, events_rep = clean_events_calendar(data_dir)
    stock_df, stock_rep = clean_inventory_stockouts(data_dir)
    train_df, train_rep = clean_train_data(sku_df, test_df, data_dir)

    macro_df.to_csv(output_dir / "macro_clean.csv", index=False)
    sku_df.to_csv(output_dir / "sku_master_clean.csv", index=False)
    events_df.to_csv(output_dir / "events_clean.csv", index=False)
    stock_df.to_csv(output_dir / "stockouts_clean.csv", index=False)
    train_df.to_csv(output_dir / "train_clean.csv", index=False)

    report = {
        "train": train_rep,
        "macro_indicators": macro_rep,
        "sku_master": sku_rep,
        "events_calendar": events_rep,
        "inventory_stockouts": stock_rep,
        "test": {
            "raw_rows": int(len(test_df)),
            "clean_rows": int(len(test_df)),
            "unique_sku_region": int(test_df.groupby(["SKU_ID", "Region"]).ngroups),
        },
    }
    with open(output_dir / "data_quality_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report

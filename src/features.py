"""Workstream 3: Feature engineering, intermittency classification, macro lead-lag & stability analysis."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import DATA_DIR, MACRO_FEATURES, OUTPUT_DIR
from .utils import month_diff


def classify_intermittency(train_enriched: pd.DataFrame) -> pd.DataFrame:
    """Classify each (SKU_ID, Region) via Syntetos-Boylan ADI and CV2 thresholds."""
    rows: list[dict[str, Any]] = []
    for (sku_id, reg), g in train_enriched.groupby(["SKU_ID", "Region"], sort=False):
        u = g.sort_values("Date")["Unconstrained_Demand"].values.astype(float)
        n = len(u)
        nz = u[u > 0]
        n_nz = len(nz)
        zero_pct = float(np.mean(u == 0))
        if n_nz == 0:
            adi = float(n)
            cv2 = 0.0
            cls = "Zero-Only"
        else:
            adi = float(n) / float(n_nz)
            mean_nz = float(np.mean(nz))
            std_nz = float(np.std(nz, ddof=1)) if n_nz > 1 else 0.0
            cv2 = (std_nz / mean_nz) ** 2 if mean_nz > 0 else 0.0
            if adi < 1.32 and cv2 < 0.49:
                cls = "Smooth"
            elif adi < 1.32 and cv2 >= 0.49:
                cls = "Erratic"
            elif adi >= 1.32 and cv2 < 0.49:
                cls = "Intermittent"
            else:
                cls = "Lumpy"
        # Also compute trailing 12m active ratio & median order interval
        u_tail = u[-12:] if len(u) >= 12 else u
        rows.append(
            {
                "SKU_ID": sku_id,
                "Region": reg,
                "History_Months": n,
                "NonZero_Months": n_nz,
                "Zero_Month_Pct": round(zero_pct, 4),
                "ADI": round(adi, 3),
                "CV2": round(cv2, 3),
                "Intermittency_Class": cls,
                "Trailing_12M_Mean": round(float(np.mean(u_tail)), 2),
                "Trailing_12M_Zero_Pct": round(float(np.mean(u_tail == 0)), 4),
            }
        )
    return pd.DataFrame(rows)


def analyze_macro_lead_lag(
    train_enriched: pd.DataFrame,
    macro_clean: pd.DataFrame,
    sku_clean: pd.DataFrame,
    output_dir: Path = OUTPUT_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute cross-correlations across lags 0..6 per Product_Family and check temporal stability."""
    # Exclude COVID peak anomaly (2020-03..2020-06) when estimating normal economic lead/lag structure
    hist = train_enriched[~train_enriched["Date"].between("2020-03", "2020-06")].copy()
    if "Powertrain_Application" not in hist.columns:
        hist = hist.merge(
            sku_clean[["SKU_ID", "Powertrain_Application"]].drop_duplicates("SKU_ID"),
            on="SKU_ID",
            how="left",
        )
    fam_monthly = (
        hist.groupby(["Date", "Product_Family"], as_index=False)["Unconstrained_Demand"]
        .sum()
        .pivot(index="Date", columns="Product_Family", values="Unconstrained_Demand")
        .sort_index()
    )
    # Also compute Powertrain_Application monthly demand for EV shift analysis
    pt_monthly = (
        hist.groupby(["Date", "Powertrain_Application"], as_index=False)["Unconstrained_Demand"]
        .sum()
        .pivot(index="Date", columns="Powertrain_Application", values="Unconstrained_Demand")
        .sort_index()
    )

    macro = macro_clean.set_index("Date").sort_index()
    lags = list(range(0, 7))

    lead_lag_rows: list[dict[str, Any]] = []
    stability_rows: list[dict[str, Any]] = []

    def _safe_corr(a: pd.Series, b: pd.Series) -> float:
        joined = pd.concat([a, b], axis=1).dropna()
        if len(joined) < 12 or joined.iloc[:, 0].std() == 0 or joined.iloc[:, 1].std() == 0:
            return 0.0
        return float(joined.iloc[:, 0].corr(joined.iloc[:, 1]))

    for fam in fam_monthly.columns:
        y = fam_monthly[fam]
        # YoY / detrended growth and level correlations
        y_detrend = y - y.rolling(12, min_periods=4).mean()
        for ind in MACRO_FEATURES:
            x = macro[ind]
            x_detrend = x - x.rolling(12, min_periods=4).mean()
            best_lag = 0
            best_corr = 0.0
            for lag in lags:
                c_lvl = _safe_corr(y, x.shift(lag))
                c_det = _safe_corr(y_detrend, x_detrend.shift(lag))
                lead_lag_rows.append(
                    {
                        "Product_Family": fam,
                        "Indicator": ind,
                        "Lag_Months": lag,
                        "Level_Corr": round(c_lvl, 4),
                        "Detrended_Corr": round(c_det, 4),
                    }
                )
                if abs(c_lvl) > abs(best_corr):
                    best_corr = c_lvl
                    best_lag = lag

            # Temporal stability: Early (2019-2022) vs Late (2023-2026)
            early_corrs = {
                lag: _safe_corr(y.loc[:"2022-12"], x.shift(lag).loc[:"2022-12"]) for lag in lags
            }
            late_corrs = {
                lag: _safe_corr(y.loc["2023-01":], x.shift(lag).loc["2023-01":]) for lag in lags
            }
            early_best = max(lags, key=lambda l: abs(early_corrs[l]))
            late_best = max(lags, key=lambda l: abs(late_corrs[l]))
            lag_shift = abs(late_best - early_best)
            same_sign = (early_corrs[early_best] * late_corrs[late_best]) >= 0
            if lag_shift <= 1 and same_sign and abs(early_corrs[early_best] - late_corrs[late_best]) < 0.30:
                stab_cls = "Stable"
            elif not same_sign:
                stab_cls = "Sign-Flip / Regime Shift"
            else:
                stab_cls = "Lag-Shifted"

            stability_rows.append(
                {
                    "Product_Family": fam,
                    "Indicator": ind,
                    "Overall_Best_Lag": best_lag,
                    "Overall_Corr": round(best_corr, 4),
                    "Early_Best_Lag_2019_2022": early_best,
                    "Early_Corr": round(early_corrs[early_best], 4),
                    "Late_Best_Lag_2023_2026": late_best,
                    "Late_Corr": round(late_corrs[late_best], 4),
                    "Lag_Shift_Months": lag_shift,
                    "Stability_Class": stab_cls,
                }
            )

    ll_df = pd.DataFrame(lead_lag_rows)
    stab_df = pd.DataFrame(stability_rows)
    ll_df.to_csv(output_dir / "macro_lead_lag_analysis.csv", index=False)
    stab_df.to_csv(output_dir / "macro_stability_analysis.csv", index=False)

    # Save EV adoption shift summary
    ev_summary = {
        "powertrain_monthly_totals": pt_monthly.reset_index().to_dict(orient="records"),
        "ev_corr_with_adoption_index": round(
            _safe_corr(pt_monthly.get("EV", pd.Series(dtype=float)), macro["EV_Adoption_Index"]), 4
        ),
        "ice_corr_with_adoption_index": round(
            _safe_corr(pt_monthly.get("ICE", pd.Series(dtype=float)), macro["EV_Adoption_Index"]), 4
        ),
    }
    with open(output_dir / "ev_shift_analysis.json", "w", encoding="utf-8") as f:
        json.dump(ev_summary, f, indent=2)
    return ll_df, stab_df


def build_event_feature_table(
    dates: list[str],
    events_df: pd.DataFrame,
) -> pd.DataFrame:
    """Expand calendar events into fast lookup flags across (Date, Region, Family, Channel, Customer)."""
    # Precompute region holidays, global price changes, and targeted disruptions per Date
    rows = []
    for d in sorted(set(dates)):
        active = events_df[(events_df["Start_YM"] <= d) & (events_df["End_YM_Filled"] >= d)]
        # Global price hike magnitude in Jan
        price_evs = active[active["Event_Type"] == "Price Change"]
        is_jan_hike = 0.0
        is_surcharge = 1 if ("2022-07" <= d <= "2022-12") else 0
        for desc in price_evs["Description"]:
            if "surcharge" in str(desc).lower():
                continue
            # extract percentage like "9.0%"
            import re
            m = re.search(r"(\d+\.?\d*)%", str(desc))
            if m:
                is_jan_hike = max(is_jan_hike, float(m.group(1)))

        is_pre_hike_window = 1 if d in ("2022-11", "2022-12") else 0
        is_post_hike_window = 1 if d in ("2023-01", "2023-02") else 0
        is_marketing = int((active["Event_Type"] == "Marketing").any())

        # Regional holidays
        hol_regs = set(active[active["Event_Type"] == "Holiday"]["Scope_Region"].dropna())
        covid_regs = set(
            active[(active["Event_Type"] == "Disruption") & active["Description"].str.contains("COVID", case=False)][
                "Scope_Region"
            ].dropna()
        )
        rows.append(
            {
                "Date": d,
                "Annual_Price_Hike_Pct": is_jan_hike,
                "Is_Raw_Mat_Surcharge": is_surcharge,
                "Is_Pre_Hike_Announcement": is_pre_hike_window,
                "Is_Post_Hike_Trough": is_post_hike_window,
                "Is_Global_Marketing_Event": is_marketing,
                "Holiday_APAC": int("Asia Pacific" in hol_regs),
                "Holiday_MEA": int("Middle East & Africa" in hol_regs),
                "Holiday_NA": int("North America" in hol_regs),
                "Holiday_EU": int("Europe" in hol_regs),
                "COVID_APAC": int("Asia Pacific" in covid_regs),
                "COVID_EU": int("Europe" in covid_regs),
                "COVID_IN": int("India" in covid_regs),
                "COVID_LATAM": int("Latin America" in covid_regs),
                "COVID_NA": int("North America" in covid_regs),
            }
        )
    return pd.DataFrame(rows)


def build_macro_lagged_features(macro_clean: pd.DataFrame) -> pd.DataFrame:
    """Create lagged macro features (lags 0, 1, 2, 3, 6) and 3m momentum without leakage."""
    m = macro_clean.sort_values("Date").copy()
    feat_df = m[["Date"]].copy()
    for col in MACRO_FEATURES:
        feat_df[f"{col}_lag0"] = m[col]
        for lag in [1, 2, 3, 6]:
            feat_df[f"{col}_lag{lag}"] = m[col].shift(lag).bfill()
        feat_df[f"{col}_mom3"] = (m[col] - m[col].shift(3).bfill()).round(3)
    return feat_df


def attach_static_and_exogenous_features(
    panel: pd.DataFrame,
    sku_df: pd.DataFrame,
    macro_lag_df: pd.DataFrame,
    event_date_df: pd.DataFrame,
) -> pd.DataFrame:
    """Attach calendar, SKU lifecycle, macro lagged, and event features to any (Date, SKU, Region) frame."""
    df = panel.copy()
    df["Year"] = df["Date"].str[:4].astype(int)
    df["Month"] = df["Date"].str[5:7].astype(int)
    df["Quarter"] = (df["Month"] - 1) // 3 + 1
    df["Sin_Month"] = np.sin(2 * np.pi * df["Month"] / 12.0)
    df["Cos_Month"] = np.cos(2 * np.pi * df["Month"] / 12.0)
    df["Sin_Month2"] = np.sin(4 * np.pi * df["Month"] / 12.0)
    df["Cos_Month2"] = np.cos(4 * np.pi * df["Month"] / 12.0)
    # --- NEW: Higher Fourier harmonics for quarterly / sub-quarterly seasonality ---
    df["Sin_Month3"] = np.sin(6 * np.pi * df["Month"] / 12.0)
    df["Cos_Month3"] = np.cos(6 * np.pi * df["Month"] / 12.0)
    df["Sin_Month4"] = np.sin(8 * np.pi * df["Month"] / 12.0)
    df["Cos_Month4"] = np.cos(8 * np.pi * df["Month"] / 12.0)
    # --- NEW: Business calendar indicators ---
    df["Is_Q4"] = (df["Month"] >= 10).astype(int)
    df["Is_Summer_Shutdown"] = (
        df["Region"].isin(["Europe", "North America"]) & df["Month"].isin([7, 8])
    ).astype(int)
    df["Time_Index"] = (df["Year"] - 2019) * 12 + (df["Month"] - 1)

    sku_cols = sku_df[
        ["SKU_ID", "Size_Class", "Powertrain_Application", "Launch_Date", "EOL_Date", "Replaces_SKU"]
    ].drop_duplicates("SKU_ID")
    df = df.merge(sku_cols, on="SKU_ID", how="left")

    # Lifecycle timing
    df["Months_Since_Launch"] = [
        month_diff(d, ld) if pd.notna(ld) else 60
        for d, ld in zip(df["Date"], df["Launch_Date"])
    ]
    df["Months_To_EOL"] = [
        month_diff(ed, d) if pd.notna(ed) else 120
        for d, ed in zip(df["Date"], df["EOL_Date"])
    ]
    df["Is_Post_EOL"] = (
        df["EOL_Date"].notna() & (df["Date"].astype(str) > df["EOL_Date"].fillna("").astype(str))
    ).astype(int)
    df["Is_Pre_Launch"] = (
        df["Launch_Date"].notna() & (df["Date"].astype(str) < df["Launch_Date"].fillna("").astype(str))
    ).astype(int)
    df["Is_EV"] = (df["Powertrain_Application"] == "EV").astype(int)
    df["Is_ICE"] = (df["Powertrain_Application"] == "ICE").astype(int)

    # Merge macro lagged features and date-level event features
    df = df.merge(macro_lag_df, on="Date", how="left")
    df = df.merge(event_date_df, on="Date", how="left")

    # Region/Channel/Customer-specific event flags (both historical and forecast window!)
    df["Is_Regional_Holiday"] = (
        ((df["Region"] == "Asia Pacific") & (df["Holiday_APAC"] == 1))
        | ((df["Region"] == "Middle East & Africa") & (df["Holiday_MEA"] == 1))
        | ((df["Region"] == "North America") & (df["Holiday_NA"] == 1))
        | ((df["Region"] == "Europe") & (df["Holiday_EU"] == 1))
    ).astype(int)

    df["Is_COVID_Month"] = (
        ((df["Region"] == "Asia Pacific") & (df["COVID_APAC"] == 1))
        | ((df["Region"] == "Europe") & (df["COVID_EU"] == 1))
        | ((df["Region"] == "India") & (df["COVID_IN"] == 1))
        | ((df["Region"] == "Latin America") & (df["COVID_LATAM"] == 1))
        | ((df["Region"] == "North America") & (df["COVID_NA"] == 1))
    ).astype(int)

    df["Is_Nexon_Strike"] = (
        (df["Customer_Name"] == "Nexon Motor Group")
        & (df["Region"] == "Europe")
        & df["Date"].between("2023-10", "2023-11")
    ).astype(int)

    df["Is_Orion_Shutdown"] = (
        (df["Customer_Name"] == "Orion Driveline")
        & (df["Region"] == "North America")
        & df["Date"].between("2027-07", "2027-08")
    ).astype(int)

    df["Is_Helios_India_Expanded"] = (
        (df["Customer_Name"] == "Helios Auto Parts")
        & (df["Region"] == "India")
        & (df["Date"] >= "2025-09")
    ).astype(int)

    df["Is_Red_Sea_Export"] = (
        (df["Sales_Channel"] == "Export") & df["Date"].between("2024-01", "2024-03")
    ).astype(int)

    # EV adoption & time-regime interactions
    df["EV_Adoption_x_Is_EV"] = df["EV_Adoption_Index_lag1"] * df["Is_EV"]
    df["EV_Adoption_x_Is_ICE"] = df["EV_Adoption_Index_lag1"] * df["Is_ICE"]
    df["Time_Index_x_Is_EV"] = df["Time_Index"] * df["Is_EV"]
    df["Time_Index_x_Is_ICE"] = df["Time_Index"] * df["Is_ICE"]
    return df


def run_feature_engineering(
    data_dir: Path = DATA_DIR,
    output_dir: Path = OUTPUT_DIR,
) -> dict[str, Any]:
    """Run Workstream 3: intermittency classification, macro lead-lag & stability, and feature prep."""
    train_enriched = pd.read_csv(output_dir / "train_enriched.csv", low_memory=False)
    macro_clean = pd.read_csv(output_dir / "macro_clean.csv", low_memory=False)
    sku_clean = pd.read_csv(output_dir / "sku_master_clean.csv", low_memory=False)
    events_clean = pd.read_csv(output_dir / "events_clean.csv", low_memory=False)

    interm_df = classify_intermittency(train_enriched)
    interm_df.to_csv(output_dir / "sku_region_intermittency.csv", index=False)

    ll_df, stab_df = analyze_macro_lead_lag(train_enriched, macro_clean, sku_clean, output_dir)

    summary = {
        "total_series_classified": int(len(interm_df)),
        "intermittency_counts": {
            str(k): int(v) for k, v in interm_df["Intermittency_Class"].value_counts().items()
        },
        "macro_lead_lag_rows": int(len(ll_df)),
        "macro_stability_counts": {
            str(k): int(v) for k, v in stab_df["Stability_Class"].value_counts().items()
        },
    }
    with open(output_dir / "feature_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary

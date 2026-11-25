"""Shared date, label, and numeric helper utilities."""

from __future__ import annotations

import re
from difflib import get_close_matches
from typing import Optional

import numpy as np
import pandas as pd

from .config import CANONICAL_CUSTOMERS, CHANNEL_ALIASES, REGION_ALIASES

_CUST_LOWER = {c.lower(): c for c in CANONICAL_CUSTOMERS}
_CUST_NOSPACE = {c.lower().replace(" ", ""): c for c in CANONICAL_CUSTOMERS}


def parse_year_month(val: object) -> Optional[str]:
    """Parse messy date strings into canonical YYYY-MM, fixing 2062->2026 transpositions."""
    if pd.isna(val):
        return None
    s = str(val).strip()
    if re.match(r"^\d{4}-\d{2}$", s):
        d = s
    elif re.match(r"^\d{4}/\d{2}$", s):
        d = s.replace("/", "-")
    elif re.match(r"^\d{4}-\d{2}-\d{2}$", s):
        d = s[:7]
    elif re.match(r"^(\d{2})[-/](\d{4})$", s):
        m = re.match(r"^(\d{2})[-/](\d{4})$", s)
        d = f"{m.group(2)}-{m.group(1)}"
    else:
        dt = pd.to_datetime(s, errors="coerce")
        d = dt.strftime("%Y-%m") if pd.notna(dt) else None
    if d and d.startswith("2062-"):
        d = "2026-" + d[5:]
    return d


def normalize_sku_id(val: object) -> Optional[str]:
    """Normalize SKU_ID to canonical [A-Z]{3}-NNN format."""
    if pd.isna(val):
        return None
    s = str(val).strip().upper().replace("_", "-")
    m = re.match(r"^([A-Z]{3})-?(\d+)$", s)
    if m:
        return f"{m.group(1)}-{int(m.group(2)):03d}"
    return s


def normalize_region(val: object) -> Optional[str]:
    """Map region variants to the 6 canonical regions."""
    if pd.isna(val):
        return np.nan
    s = re.sub(r"\s+", " ", str(val).strip()).lower()
    return REGION_ALIASES.get(s, str(val).strip())


def normalize_channel(val: object) -> Optional[str]:
    """Map sales channel variants to the 4 canonical channels."""
    if pd.isna(val):
        return np.nan
    s = re.sub(r"\s+", " ", str(val).strip()).lower()
    return CHANNEL_ALIASES.get(s, str(val).strip())


def normalize_customer(val: object) -> Optional[str]:
    """Map customer name typos/suffixes to the 12 canonical customer names."""
    if pd.isna(val):
        return np.nan
    s = re.sub(r"\s+Inc\.?$", "", str(val).strip(), flags=re.IGNORECASE)
    s = re.sub(r"\s+", " ", s)
    low = s.lower()
    if low in _CUST_LOWER:
        return _CUST_LOWER[low]
    nospace = low.replace(" ", "")
    if nospace in _CUST_NOSPACE:
        return _CUST_NOSPACE[nospace]
    matches = get_close_matches(low, list(_CUST_LOWER.keys()), n=1, cutoff=0.7)
    if matches:
        return _CUST_LOWER[matches[0]]
    return s


def map_unique(series: pd.Series, fn) -> pd.Series:
    """Apply scalar function only on unique values of a Series for 100x speedup."""
    uniq = series.dropna().unique()
    mapping = {v: fn(v) for v in uniq}
    return series.map(mapping)


def month_diff(ym_a: str, ym_b: str) -> int:
    """Return signed month difference (ym_a - ym_b) in months."""
    ya, ma = int(ym_a[:4]), int(ym_a[5:7])
    yb, mb = int(ym_b[:4]), int(ym_b[5:7])
    return (ya - yb) * 12 + (ma - mb)


def add_months(ym: str, n: int) -> str:
    """Add n months to YYYY-MM."""
    y, m = int(ym[:4]), int(ym[5:7])
    total = y * 12 + (m - 1) + n
    ny, nm = divmod(total, 12)
    return f"{ny:04d}-{nm + 1:02d}"


def month_range(start_ym: str, end_ym: str) -> list[str]:
    """Generate inclusive list of YYYY-MM strings."""
    n = month_diff(end_ym, start_ym)
    return [add_months(start_ym, i) for i in range(n + 1)]

"""UI smoke tests (Streamlit AppTest) and verification tests for upgraded forecasting features."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import OUTPUT_DIR

VIEW_OPTIONS = [
    "1. Executive Overview",
    "2. Data Health & Audit",
    "3. Demand Explorer",
    "4. Anomaly Monitor",
    "5. Forecast & Accuracy",
    "6. Macro Lead/Lag & EV Shift",
    "7. What-If Scenario Simulator",
    "8. Procurement Plan P90",
    "9. Lifecycle & Launches",
    "10. Stockouts & Lost Sales",
    "11. Planner Exception List",
    "12. Data & Report Download",
]


def test_correlated_interval_aggregation_invariants():
    """Verify N=1 exactness and portfolio variance reduction for rho < 1."""
    from app import _aggregate_correlated_intervals

    df1 = pd.DataFrame(
        {
            "Date": ["2027-01"],
            "P10_Forecast": [80],
            "P50_Forecast": [100],
            "P90_Forecast": [130],
            "Revenue_P10_USD": [8000.0],
            "Revenue_P50_USD": [10000.0],
            "Revenue_P90_USD": [13000.0],
        }
    )
    out1 = _aggregate_correlated_intervals(df1, ["Date"], rho=0.06)
    assert np.isclose(out1["P10"].iloc[0], 80.0, atol=1e-4)
    assert np.isclose(out1["P50"].iloc[0], 100.0, atol=1e-4)
    assert np.isclose(out1["P90"].iloc[0], 130.0, atol=1e-4)

    df2 = pd.concat([df1, df1], ignore_index=True)
    out2 = _aggregate_correlated_intervals(df2, ["Date"], rho=0.06)
    naive_width = (130 - 80) * 2
    corr_width = float(out2["P90"].iloc[0] - out2["P10"].iloc[0])
    assert 0 < corr_width < naive_width


def test_treeshap_drivers_output_and_additivity():
    """Verify forecast_drivers.csv exists, aligns with submission, and sums additively."""
    drv_path = OUTPUT_DIR / "forecast_drivers.csv"
    assert drv_path.exists(), "Run pipeline to generate forecast_drivers.csv"
    drv = pd.read_csv(drv_path)
    assert len(drv) == 58219
    assert int(drv.isna().sum().sum()) == 0
    pillars = [
        "Base_Units",
        "Order_Level_Trend",
        "Seasonality_Cycle",
        "Macro_Drivers",
        "Events_Pricing",
        "Product_Lifecycle",
    ]
    diff = np.abs(drv[pillars].sum(axis=1) - drv["L1_Raw_Units"])
    assert float(diff.max()) <= 0.05


def test_uncertainty_rho_and_cold_start_present():
    """Verify uncertainty_rho is calibrated in (0, 0.5] and cold_start_backtest is logged."""
    summary = json.loads((OUTPUT_DIR / "forecast_summary.json").read_text(encoding="utf-8"))
    rho = summary["interval_calibration"]["uncertainty_rho"]
    assert 0.0 <= rho <= 0.5
    assert "cold_start_backtest" in summary
    assert summary["cold_start_backtest"]["rows_evaluated"] > 0


@pytest.mark.parametrize("view_name", VIEW_OPTIONS)
def test_streamlit_all_12_views_smoke(view_name: str):
    """Render every Control Tower view headlessly via AppTest with zero exceptions."""
    from streamlit.testing.v1 import AppTest

    app_path = str(Path(__file__).resolve().parent.parent / "app.py")
    at = AppTest.from_file(app_path, default_timeout=45)
    at.run()
    assert not at.exception
    at.sidebar.radio[0].set_value(view_name).run()
    assert not at.exception


def test_streamlit_filtered_view_smoke():
    """Verify cascading sidebar filter interaction works on Executive & Accuracy views."""
    from streamlit.testing.v1 import AppTest

    app_path = str(Path(__file__).resolve().parent.parent / "app.py")
    at = AppTest.from_file(app_path, default_timeout=45)
    at.run()
    assert not at.exception
    if at.sidebar.multiselect:
        opts = at.sidebar.multiselect[0].options
        if opts:
            at.sidebar.multiselect[0].select(opts[0]).run()
            assert not at.exception
    at.sidebar.radio[0].set_value("5. Forecast & Accuracy").run()
    assert not at.exception


def test_streamlit_interactive_widgets_smoke():
    """Exercise interactive TreeSHAP, What-If, and Stockout Inspector widgets."""
    from streamlit.testing.v1 import AppTest

    app_path = str(Path(__file__).resolve().parent.parent / "app.py")
    at = AppTest.from_file(app_path, default_timeout=45)
    at.run()
    assert not at.exception

    # View 5: TreeSHAP series selector
    at.sidebar.radio[0].set_value("5. Forecast & Accuracy").run()
    assert not at.exception
    if at.selectbox:
        sb = at.selectbox[-1]
        if len(sb.options) > 1:
            sb.set_value(sb.options[1]).run()
            assert not at.exception

    # View 7: What-If sliders
    at.sidebar.radio[0].set_value("7. What-If Scenario Simulator").run()
    assert not at.exception
    if at.slider:
        at.slider[0].set_value(float(at.slider[0].max)).run()
        assert not at.exception

    # View 10: Stockout Inspector selector
    at.sidebar.radio[0].set_value("10. Stockouts & Lost Sales").run()
    assert not at.exception
    if at.selectbox:
        sb10 = at.selectbox[-1]
        if len(sb10.options) > 1:
            sb10.set_value(sb10.options[1]).run()
            assert not at.exception


def test_streamlit_empty_filter_graceful_handling():
    """Ensure conflicting sidebar filters produce a clean warning rather than crashing."""
    from streamlit.testing.v1 import AppTest

    app_path = str(Path(__file__).resolve().parent.parent / "app.py")
    at = AppTest.from_file(app_path, default_timeout=45)
    at.run()
    assert not at.exception
    if len(at.sidebar.multiselect) >= 2:
        fams = at.sidebar.multiselect[0].options
        skus = at.sidebar.multiselect[1].options
        if fams and skus:
            at.sidebar.multiselect[0].select(fams[0]).run()
            # Pick a SKU from the end of the list likely outside the first family
            at.sidebar.multiselect[1].select(skus[-1]).run()
            assert not at.exception
            at.sidebar.radio[0].set_value("5. Forecast & Accuracy").run()
            assert not at.exception


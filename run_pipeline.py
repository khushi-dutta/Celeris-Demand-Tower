"""One-command end-to-end Celeris Automobili Demand Forecasting & Planning pipeline."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from src.anomalies import detect_and_reconstruct
from src.cleaning import run_cleaning
from src.config import DATA_DIR, OUTPUT_DIR
from src.features import run_feature_engineering
from src.forecasting import run_forecasting


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Celeris Automobili end-to-end cleaning, anomaly detection, feature engineering, and forecasting."
    )
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument(
        "--skip-cleaning",
        action="store_true",
        help="Skip cleaning & anomalies if outputs already exist.",
    )
    args = parser.parse_args()

    t_start = time.time()
    if not args.skip_cleaning:
        print("[1/4] Cleaning raw datasets...")
        c_rep = run_cleaning(args.data_dir, args.output_dir)
        print(f"      Clean rows: {c_rep['train']['clean_rows']:,} | Issues resolved & logged.")

        print("[2/4] Detecting anomalies & reconstructing unconstrained demand...")
        a_rep = detect_and_reconstruct(args.output_dir)
        print(
            f"      Known stockouts: {a_rep['known_stockouts']:,} | Unlisted: {a_rep['unlisted_stockouts_detected']:,} | "
            f"Anomaly register: {a_rep['anomaly_register_rows']:,}"
        )

        print("[3/4] Engineering drivers, intermittency classes & macro lead-lag stability...")
        f_rep = run_feature_engineering(args.data_dir, args.output_dir)
        print(f"      Series classified: {f_rep['total_series_classified']:,}")

    print("[4/4] Running 19-month rolling backtest, LightGBM/SBA ensemble, P10/P50/P90 & reconciliation...")
    fc_rep = run_forecasting(args.data_dir, args.output_dir)
    print(f"      Submission rows: {fc_rep['submission_rows']:,} | Recon error: {fc_rep['hierarchy_reconciliation_max_diff']}")
    print("      Backtest summary (Avg WAPE% / Bias% across 19m folds):")
    for m_name, vals in fc_rep["backtest_summary"].items():
        print(f"        - {m_name:24s}: WAPE={vals['WAPE_Pct']:.2f}%, Bias={vals['Bias_Pct']:+.2f}%")

    print(f"Pipeline finished in {time.time() - t_start:.1f}s -> outputs saved to {args.output_dir}")


if __name__ == "__main__":
    main()

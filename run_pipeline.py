"""One-command end-to-end Celeris Automobili Demand Forecasting & Planning pipeline."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import lightgbm
import numpy
import pandas
import sklearn

from src.anomalies import detect_and_reconstruct
from src.cleaning import run_cleaning
from src.config import (
    DATA_DIR,
    FORECAST_HORIZON,
    OUTPUT_DIR,
    TEST_END,
    TEST_START,
    TRAIN_END,
    TRAIN_START,
)
from src.features import run_feature_engineering
from src.forecasting import run_forecasting


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _preprocessing_code_hash() -> str:
    src_dir = Path(__file__).resolve().parent / "src"
    h = hashlib.sha256()
    for fname in ["config.py", "utils.py", "cleaning.py", "anomalies.py", "features.py"]:
        p = src_dir / fname
        if p.exists():
            h.update(p.read_bytes())
    return h.hexdigest()


def _input_hashes(data_dir: Path) -> dict[str, str]:
    out = {}
    for p in sorted(data_dir.glob("*.csv")):
        out[p.name] = _sha256_file(p)
    return out


def _git_revision() -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        return res.stdout.strip() or "unavailable"
    except OSError:
        return "unavailable"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Celeris Automobili end-to-end cleaning, anomaly detection, feature engineering, and forecasting."
    )
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument(
        "--skip-cleaning",
        action="store_true",
        help="Skip cleaning & anomalies only if manifest confirms preprocessing code and inputs are unchanged.",
    )
    args = parser.parse_args()

    t_start = time.time()
    manifest_path = args.output_dir / "run_manifest.json"
    cur_prep_hash = _preprocessing_code_hash()
    cur_in_hashes = _input_hashes(args.data_dir)

    if args.skip_cleaning:
        if not manifest_path.exists():
            raise RuntimeError(
                "Cannot use --skip-cleaning without an existing outputs/run_manifest.json. Run full pipeline first."
            )
        prev_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if prev_manifest.get("preprocessing_code_hash") != cur_prep_hash:
            raise RuntimeError(
                "Preprocessing code changed since last run; refusing --skip-cleaning to prevent stale outputs."
            )
        if prev_manifest.get("input_hashes") != cur_in_hashes:
            raise RuntimeError(
                "Input data hashes changed since last run; refusing --skip-cleaning to prevent stale outputs."
            )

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
    elapsed_s = round(time.time() - t_start, 2)
    print(f"      Submission rows: {fc_rep['submission_rows']:,} | Recon error: {fc_rep['hierarchy_reconciliation_max_diff']}")
    print("      Backtest summary (Avg WAPE% / Bias% across 19m folds):")
    for m_name, vals in fc_rep["backtest_summary"].items():
        print(f"        - {m_name:28s}: WAPE={vals['WAPE_Pct']:.2f}%, Bias={vals['Bias_Pct']:+.2f}%")

    manifest: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": elapsed_s,
        "git_revision": _git_revision(),
        "skip_cleaning": bool(args.skip_cleaning),
        "preprocessing_code_hash": cur_prep_hash,
        "input_hashes": cur_in_hashes,
        "config": {
            "TRAIN_START": TRAIN_START,
            "TRAIN_END": TRAIN_END,
            "TEST_START": TEST_START,
            "TEST_END": TEST_END,
            "FORECAST_HORIZON": FORECAST_HORIZON,
            "backtest_cutoffs": ["2023-09", "2025-03"],
            "seeds": {"lgbm_l1": 11, "lgbm_tweedie": 42, "lgbm_quantile": 42, "bootstrap": 42},
        },
        "dependencies": {
            "python": platform.python_version(),
            "pandas": pandas.__version__,
            "numpy": numpy.__version__,
            "lightgbm": lightgbm.__version__,
            "scikit_learn": sklearn.__version__,
        },
    }
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"Pipeline finished in {elapsed_s:.1f}s -> outputs saved to {args.output_dir}")


if __name__ == "__main__":
    main()

"""Run every stage in order, from the repository root:  python code/run_pipeline.py

Stage 01 re-downloads the prices from Yahoo Finance and overwrites data/raw/. The paper uses
the snapshot committed in data/raw/, so the default skips it; pass --download to include it.
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

STAGES = [
    "02_build_stock_table.py",
    "03_pairs.py",
    "03b_cluster_robustness.py",
    "04_events.py",
    "05_models.py",
    "06_trading.py",
    "07_make_figures.py",
    "08_make_tables.py",
]


def main() -> None:
    root = Path(__file__).resolve().parent
    stages = (["01_get_data.py"] if "--download" in sys.argv else []) + STAGES
    for script in stages:
        t0 = time.time()
        print(f"\n=== {script} ===", flush=True)
        result = subprocess.run([sys.executable, str(root / script)], cwd=str(root.parent))
        if result.returncode != 0:
            raise SystemExit(f"Failed at {script} (exit code {result.returncode})")
        print(f"--- {script} finished in {time.time() - t0:.0f} s", flush=True)
    print("\nPipeline complete.")


if __name__ == "__main__":
    main()

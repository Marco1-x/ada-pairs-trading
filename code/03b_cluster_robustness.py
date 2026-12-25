"""Stage 3b: robustness of the clustering result to the random seed.

K-means and Gaussian-mixture clusters depend on their random initialisation. A single run
can therefore make clusters look better or worse than sector pairs by chance. This script
repeats the cluster-based selection of 03_pairs.py for several seeds (config: robustness.seeds)
and stores the out-of-sample persistence of every run. Sector pairs do not depend on a seed
and are taken from data/processed/pair_persistence.csv.

Output: data/processed/cluster_seed_persistence.csv
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import helpers
from helpers import (
    candidate_pairs_cluster,
    ensure_dirs,
    load_config,
    log_returns,
    make_windows,
    pca_cluster,
    select_and_test,
    window_inputs,
)


_EG_CACHE: dict = {}
_eg_uncached = helpers.engle_granger


def _eg_cached(y: pd.Series, x: pd.Series):
    """Engle-Granger results do not depend on the seed: reuse them across seeds."""
    key = (y.name, x.name, y.index[0], y.index[-1], len(y))
    if key not in _EG_CACHE:
        _EG_CACHE[key] = _eg_uncached(y, x)
    return _EG_CACHE[key]


helpers.engle_granger = _eg_cached  # used by helpers.select_and_test


def run_seeds(seed_list: list[int]) -> list[dict]:
    return [r for seed in seed_list for r in run_seed(seed)]


def run_seed(seed: int) -> list[dict]:
    cfg = load_config()
    raw_dir = Path(cfg["paths"]["raw_dir"])
    prices = pd.read_csv(raw_dir / "prices_adj_close.csv", index_col=0, parse_dates=True).sort_index()
    returns = log_returns(prices)
    logp = np.log(prices).replace([np.inf, -np.inf], np.nan)
    windows = make_windows(prices.index, cfg["windows"]["formation_days"],
                           cfg["windows"]["trading_days"], cfg["windows"]["step_days"])
    rows = []
    for wi, (f_start, f_end, t_start, t_end) in enumerate(windows):
        form_rets, form_logp, n_avail = window_inputs(prices, logp, returns, f_start, f_end)
        if n_avail < 6:
            continue
        clusters = pca_cluster(form_rets, seed=seed)
        for method in ["cluster_kmeans", "cluster_gmm"]:
            cand = candidate_pairs_cluster(clusters, col=method)
            _, summary = select_and_test(method, cand, form_rets, form_logp, logp, t_start, t_end, cfg)
            if summary is not None:
                rows.append({"seed": seed, "window_id": wi, **summary})
    print(f"seed {seed} done")
    return rows


def main() -> None:
    cfg = load_config()
    processed_dir = Path(cfg["paths"]["processed_dir"])
    ensure_dirs([processed_dir])
    seeds = list(cfg["robustness"]["seeds"])
    chunks = [seeds[0::2], seeds[1::2]]  # two worker processes, each with its own cache
    with ProcessPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(run_seeds, chunks))
    out = pd.DataFrame([r for rows in results for r in rows])
    out.to_csv(processed_dir / "cluster_seed_persistence.csv", index=False)
    print(out.groupby(["selection_method", "seed"])["persistence_rate"].mean().groupby("selection_method").describe())


if __name__ == "__main__":
    main()

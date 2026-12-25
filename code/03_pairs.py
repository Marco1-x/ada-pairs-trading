"""Stage 3: candidate pairs, cointegration filter and out-of-sample persistence.

For every rolling window: build candidate pairs (same sector, PCA + k-means, PCA + GMM),
keep the most correlated candidates, test them with Engle-Granger, control the false
discovery rate with Benjamini-Hochberg, keep half-lives between 2 and 60 days, then
re-test each kept pair on the following trading window.

Outputs: data/processed/selected_pairs.csv, data/processed/pair_persistence.csv
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from helpers import (
    candidate_pairs_cluster,
    candidate_pairs_sector,
    ensure_dirs,
    load_config,
    log_returns,
    make_windows,
    pca_cluster,
    select_and_test,
    window_inputs,
)


def main() -> None:
    cfg = load_config()
    raw_dir = Path(cfg["paths"]["raw_dir"])
    processed_dir = Path(cfg["paths"]["processed_dir"])
    ensure_dirs([processed_dir])

    prices = pd.read_csv(raw_dir / "prices_adj_close.csv", index_col=0, parse_dates=True).sort_index()
    sectors = pd.read_csv(raw_dir / "sectors.csv")
    returns = log_returns(prices)
    logp = np.log(prices).replace([np.inf, -np.inf], np.nan)
    windows = make_windows(prices.index, cfg["windows"]["formation_days"],
                           cfg["windows"]["trading_days"], cfg["windows"]["step_days"])

    all_kept, persistence_rows = [], []
    for wi, (f_start, f_end, t_start, t_end) in enumerate(windows):
        form_rets, form_logp, n_avail = window_inputs(prices, logp, returns, f_start, f_end)
        if n_avail < 6:
            continue
        clusters = pca_cluster(form_rets, seed=cfg["project"]["seed"])
        candidates = {
            "sector": candidate_pairs_sector(sectors, set(form_rets.columns)),
            "cluster_kmeans": candidate_pairs_cluster(clusters, col="cluster_kmeans"),
            "cluster_gmm": candidate_pairs_cluster(clusters, col="cluster_gmm"),
        }
        for method, cand in candidates.items():
            tests, summary = select_and_test(method, cand, form_rets, form_logp, logp, t_start, t_end, cfg)
            if tests is None:
                continue
            tests["window_id"] = wi
            tests["formation_start"], tests["formation_end"] = f_start, f_end
            tests["trading_start"], tests["trading_end"] = t_start, t_end
            tests["selection_method"] = method
            all_kept.append(tests)
            persistence_rows.append({"window_id": wi, **summary})
        print(f"Window {wi}: {f_start.date()} -> {t_end.date()}")

    selected = pd.concat(all_kept, ignore_index=True).drop_duplicates(
        subset=["window_id", "selection_method", "ticker_a", "ticker_b"])
    selected.to_csv(processed_dir / "selected_pairs.csv", index=False)
    pd.DataFrame(persistence_rows).to_csv(processed_dir / "pair_persistence.csv", index=False)
    print(f"Saved {len(selected)} selected pair instances over {len(windows)} windows.")


if __name__ == "__main__":
    main()

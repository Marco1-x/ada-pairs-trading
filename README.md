# Machine Learning for Pairs Trading in Swiss Equities

Individual semester project, Advanced Data Analytics, HEC Lausanne, autumn 2026.
Author: Marc Aurel Amoussou.

The project asks two questions about pairs trading on Swiss stocks (2010-2025):

1. **Selection.** Do pairs found by clustering stock returns (PCA + k-means or a Gaussian
   mixture) stay cointegrated out of sample more often than pairs taken from the same sector?
2. **Timing.** When a pair's spread diverges, can a classifier predict whether it will converge
   within 20 trading days, and does trading only its "good" signals beat trading every signal
   after transaction costs?

| Deliverable | Where |
|---|---|
| Research paper (SIAM style) | [`paper/paper.pdf`](paper/paper.pdf) |
| Recording (about 15 minutes) | [`recording.mp4`](recording.mp4) (narration generated with ElevenLabs, see the declaration of tools) |
| Data | `data/raw/` (snapshot used in the paper), `data/processed/` |
| Code | `code/` (one script per stage), `notebooks/` (one notebook per stage) |

## Install

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Python 3.11 to 3.13. `requirements.txt` pins the exact versions that produced the results.

## Reproduce

From the repository root:

```bash
python code/run_pipeline.py
```

This runs every stage in order, from the committed data snapshot, and regenerates all
outputs, every figure in `figures/` and every table and number of the paper in `paper/tables/`.

| Stage | Script | Produces |
|---|---|---|
| 1. Get the data (optional, see below) | `01_get_data.py` | `data/raw/prices_adj_close.csv`, `sectors.csv`, `coverage_report.csv` |
| 2. Clean / stock table | `02_build_stock_table.py` | `data/processed/stocks.csv`, `data_summary.csv` |
| 3. Pair selection | `03_pairs.py` | `data/processed/selected_pairs.csv`, `pair_persistence.csv` |
| 3b. Clustering robustness (20 seeds) | `03b_cluster_robustness.py` | `data/processed/cluster_seed_persistence.csv` |
| 4. Divergence events and labels | `04_events.py` | `data/processed/events_labeled.csv` |
| 5. Models, walk-forward validation | `05_models.py` | `models/*.csv`, `data/processed/events_with_predictions.csv` |
| 6. Trading net of costs | `06_trading.py` | `reports/*.csv` |
| 7. Figures | `07_make_figures.py` | `figures/fig_0*.png` |
| 8. Tables and numbers for the paper | `08_make_tables.py` | `paper/tables/*.tex` |

Each stage reads what the previous one saved, so any stage can be re-run on its own
(`python code/05_models.py`, for example). Shared functions live in `code/helpers.py`;
all parameters are in `config.yaml`. The notebooks in `notebooks/` read the outputs of one
stage each and run top to bottom in a fresh kernel.

To rebuild the paper after the pipeline: open `paper/` in Overleaf (or run
`latexmk -pdf paper.tex` inside `paper/`). It reads `paper/tables/` and `figures/`.

**Running time and resources.** About 15 minutes on a 2-core machine with no GPU
(stage 3b, the 20-seed robustness check, takes about 12 of them on two processes; stage 3
about 3; everything else under a minute). Nothing beyond the provided Nuvolos workspace is
needed. A clean clone run with `python code/run_pipeline.py` reproduces every committed output
byte for byte.

## Data

* **Source.** Daily adjusted closing prices and sector labels from Yahoo Finance, downloaded with
  the `yfinance` package for the 117 Swiss tickers listed in `data/raw/tickers_sw.csv`
  (shares listed on SIX Swiss Exchange). 97 tickers returned prices: 81 with the full
  2010-2025 history and 16 that start later or stop early (listings, mergers, delistings).
* **Cleaning.** Prices are not filled or interpolated. A stock enters a rolling window only if it
  has a price on every day of that window's one-year formation period. Details in Section 5
  of the paper.
* **Snapshot.** Yahoo Finance revises adjusted prices over time, so a new download will not give
  exactly the same numbers. The snapshot used in the paper is committed in `data/raw/` and
  `python code/run_pipeline.py` uses it. `python code/run_pipeline.py --download` re-downloads
  the data first (this overwrites the snapshot).
* **Licence.** Yahoo Finance data is provided for personal, non-commercial use under Yahoo's
  terms of service. The snapshot is included only so that this academic work can be
  reproduced; it must not be redistributed or used commercially. `code/01_get_data.py`
  re-creates it.

## Declaration of tools

Generative AI was used in this project. What it was used for is listed in the appendix of the
paper (Requirement 5) and in [`AI_DISCLOSURE.md`](AI_DISCLOSURE.md).

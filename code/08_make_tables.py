"""Stage 8: every table of the paper, and every number quoted in its text.

Writes LaTeX files to paper/tables/: one file per table, plus numbers.tex, which defines a
macro for each number cited in the text, so the paper never contains a hand-typed result.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from helpers import ensure_dirs, load_config, make_windows

OUT = Path("paper/tables")
NAMES = {"sector": "Same sector", "cluster_kmeans": "PCA + $k$-means", "cluster_gmm": "PCA + GMM",
         "logistic_regression": "Logistic regression", "random_forest": "Random forest",
         "mlp_small": "Neural network (MLP)", "benchmark_trade_all": "Trade every signal"}


def pct(x: float, d: int = 1) -> str:
    return f"{100 * x:.{d}f}\\%"


def write(name: str, text: str) -> None:
    (OUT / name).write_text(text, encoding="utf-8")


def two_prop_z(k1: int, n1: int, k2: int, n2: int) -> tuple[float, float]:
    p = (k1 + k2) / (n1 + n2)
    se = np.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    z = (k1 / n1 - k2 / n2) / se
    return float(z), float(2 * (1 - stats.norm.cdf(abs(z))))


def main() -> None:
    cfg = load_config()
    processed = Path(cfg["paths"]["processed_dir"])
    models = Path(cfg["paths"]["models_dir"])
    reports = Path(cfg["paths"]["reports_dir"])
    ensure_dirs([OUT])
    num: dict[str, str] = {}

    # --- Data -------------------------------------------------------------------------------
    ds = pd.read_csv(processed / "data_summary.csv").iloc[0]
    stocks = pd.read_csv(processed / "stocks.csv")
    num.update(nStocks=str(ds.tickers_with_data), nFull=str(ds.full_history_count),
               nPartial=str(ds.partial_history_count), nDays=f"{ds.trading_days:,}",
               firstDate=str(ds.start_date), lastDate=str(ds.end_date),
               nSectors=str(stocks["sector"].nunique()))
    sec = stocks.groupby("sector").agg(n=("ticker", "size"),
                                       full=("status", lambda s: int((s == "full_history").sum())))
    sec = sec.sort_values("n", ascending=False)
    lines = [f"{s} & {r.n} & {r.full} \\\\" for s, r in sec.iterrows()]
    write("tab_sectors.tex", "\\begin{tabular}{lrr}\n\\toprule\nSector (Yahoo Finance) & Stocks & Full history \\\\\n"
          "\\midrule\n" + "\n".join(lines) + f"\n\\midrule\nTotal & {sec.n.sum()} & {sec.full.sum()} \\\\\n\\bottomrule\n\\end{{tabular}}\n")

    # --- Pair selection and persistence ------------------------------------------------------
    pp = pd.read_csv(processed / "pair_persistence.csv")
    seeds = pd.read_csv(processed / "cluster_seed_persistence.csv")
    pairs = pd.read_csv(processed / "selected_pairs.csv")
    idx = pd.read_csv(Path(cfg["paths"]["raw_dir"]) / "prices_adj_close.csv", index_col=0, parse_dates=True).index
    num["nWindows"] = str(len(make_windows(idx.sort_values(), cfg["windows"]["formation_days"],
                                           cfg["windows"]["trading_days"], cfg["windows"]["step_days"])))
    by_seed = seeds.groupby(["selection_method", "seed"])["persistence_rate"].mean().unstack(0)
    rows = []
    sector = pp[pp.selection_method == "sector"]
    for m in ["sector", "cluster_kmeans", "cluster_gmm"]:
        g = pp[pp.selection_method == m]
        pooled = g.pairs_persistent_next_window.sum() / g.pairs_kept.sum()
        if m == "sector":
            seed_txt = "--- & ---"
        else:
            v = by_seed[m]
            seed_txt = f"{pct(v.mean())} $\\pm$ {pct(v.std(), 1)} & {pct(v.min())}--{pct(v.max())}"
            num[f"seedMean{m.split('_')[1].capitalize()}"] = pct(v.mean())
            num[f"seedSd{m.split('_')[1].capitalize()}"] = pct(v.std())
            num[f"seedMin{m.split('_')[1].capitalize()}"] = pct(v.min())
            num[f"seedMax{m.split('_')[1].capitalize()}"] = pct(v.max())
            num[f"seedAbove{m.split('_')[1].capitalize()}"] = str(int((v > sector.persistence_rate.mean()).sum()))
            z, p = two_prop_z(int(g.pairs_persistent_next_window.sum()), int(g.pairs_kept.sum()),
                              int(sector.pairs_persistent_next_window.sum()), int(sector.pairs_kept.sum()))
            num[f"z{m.split('_')[1].capitalize()}"] = f"{z:.2f}"
            num[f"p{m.split('_')[1].capitalize()}"] = f"{p:.2f}"
        key = {"sector": "Sector", "cluster_kmeans": "Kmeans", "cluster_gmm": "Gmm"}[m]
        num[f"persist{key}"] = pct(g.persistence_rate.mean())
        num[f"pooled{key}"] = pct(pooled)
        num[f"kept{key}"] = f"{g.pairs_kept.mean():.1f}"
        num[f"keptTotal{key}"] = str(int(g.pairs_kept.sum()))
        rows.append(f"{NAMES[m]} & {len(g)} & {g.pairs_kept.mean():.1f} & {pct(g.persistence_rate.mean())} & "
                    f"{int(g.pairs_persistent_next_window.sum())}/{int(g.pairs_kept.sum())} ({pct(pooled)}) & {seed_txt} \\\\")
    num["nSeeds"] = str(seeds.seed.nunique())
    write("tab_persistence.tex",
          "\\begin{tabular}{lrrrrrr}\n\\toprule\n & Windows & Pairs kept & Persistence & Pooled & "
          "\\multicolumn{2}{c}{Across seeds} \\\\\n & with pairs & per window & (mean) & persistent/kept & mean $\\pm$ sd & range \\\\\n"
          "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

    # --- Events -----------------------------------------------------------------------------
    ev = pd.read_csv(processed / "events_labeled.csv")
    num.update(nEvents=f"{len(ev):,}", nConverged=f"{int(ev.label_converged_20d.sum()):,}",
               convRate=pct(ev.label_converged_20d.mean()),
               medDays=f"{ev.loc[ev.label_converged_20d == 1, 'days_to_convergence'].median():.0f}")

    # --- Models -----------------------------------------------------------------------------
    ms = pd.read_csv(models / "model_summary.csv")
    cv = pd.read_csv(models / "cv_scores.csv")
    best = pd.read_csv(models / "best_model.csv").loc[0, "best_model"]
    ewp = pd.read_csv(processed / "events_with_predictions.csv")
    num.update(nFolds=str(cv.test_year.nunique()), firstTestYear=str(int(cv.test_year.min())),
               lastTestYear=str(int(cv.test_year.max())), nOos=f"{int(ewp.pred_prob_converged.notna().sum()):,}",
               bestModel=NAMES[best].lower().replace("(mlp)", "").strip())
    rows = []
    for r in ms.itertuples():
        key = {"logistic_regression": "Logit", "random_forest": "Rf", "mlp_small": "Mlp"}[r.model]
        num[f"auc{key}"] = f"{r.auc_mean:.3f}"
        num[f"aucSd{key}"] = f"{r.auc_std:.3f}"
        num[f"folds{key}"] = str(int(r.folds_auc_above_half))
        rows.append(f"{NAMES[r.model]} & {r.auc_mean:.3f} ({r.auc_std:.3f}) & {int(r.folds_auc_above_half)}/{int(r.folds)} & "
                    f"{pct(r.precision)} & {pct(r.recall)} & {pct(r.share_traded)} \\\\")
    write("tab_models.tex",
          "\\begin{tabular}{lrrrrr}\n\\toprule\nModel & AUC mean (sd) & Folds AUC$>$0.5 & Precision & Recall & Share traded \\\\\n"
          "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

    # --- Trading ----------------------------------------------------------------------------
    tc = pd.read_csv(reports / "trading_comparison.csv")
    rows = []
    order = ["benchmark_trade_all", "challenger_logistic_regression", "challenger_random_forest", "challenger_mlp_small"]
    for c in cfg["trading"]["cost_bps_per_side"]:
        rows.append(f"\\multicolumn{{5}}{{l}}{{\\emph{{{c} bp per side}}}} \\\\")
        for s in order:
            r = tc[(tc.strategy == s) & (tc.cost_bps_side == c)].iloc[0]
            label = NAMES[s] if s == "benchmark_trade_all" else "Filter: " + NAMES[s.replace("challenger_", "")]
            rows.append(f"\\quad {label} & {r.trades:,} & {pct(r.hit_rate)} & {100 * r.avg_net_return_trade:+.2f}\\% & {r.per_trade_sharpe:+.2f} \\\\")
            key = {"benchmark_trade_all": "Bench", "challenger_logistic_regression": "Logit",
                   "challenger_random_forest": "Rf", "challenger_mlp_small": "Mlp"}[s]
            cw = {5: "Five", 10: "Ten", 20: "Twenty"}[c]
            num[f"ret{key}{cw}"] = f"{100 * r.avg_net_return_trade:+.2f}\\%"
            num[f"hit{key}{cw}"] = pct(r.hit_rate)
            num[f"trades{key}"] = f"{r.trades:,}"
            num[f"sharpe{key}{cw}"] = f"{r.per_trade_sharpe:+.2f}"
    write("tab_trading.tex",
          "\\begin{tabular}{lrrrr}\n\\toprule\nStrategy & Trades & Hit rate & Avg.\\ net return & Per-trade Sharpe \\\\\n"
          "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    b5 = tc[(tc.strategy == "benchmark_trade_all") & (tc.cost_bps_side == 5)].iloc[0]
    num["holdDays"] = f"{b5.avg_holding_days:.1f}"
    num["grossBench"] = f"{100 * (b5.avg_net_return_trade + 4 * 5 / 10000):+.2f}\\%"

    fd = pd.read_csv(reports / "filter_difference.csv")
    rows = []
    for r in fd.itertuples():
        key = {"logistic_regression": "Logit", "random_forest": "Rf", "mlp_small": "Mlp"}[r.model]
        num[f"diffT{key}"] = f"{r.welch_t:.2f}"
        num[f"diffP{key}"] = f"{r.p_value:.3f}"
        rows.append(f"{NAMES[r.model]} & {r.n_traded:,} & {100 * r.mean_gross_traded:+.2f}\\% & {r.n_skipped:,} & "
                    f"{100 * r.mean_gross_skipped:+.2f}\\% & {r.welch_t:+.2f} & {r.p_value:.3f} \\\\")
    write("tab_filter.tex",
          "\\begin{tabular}{lrrrrrr}\n\\toprule\n & \\multicolumn{2}{c}{Traded} & \\multicolumn{2}{c}{Skipped} & & \\\\\n"
          "Filter & $n$ & mean gross & $n$ & mean gross & Welch $t$ & $p$ \\\\\n\\midrule\n" + "\n".join(rows) +
          "\n\\bottomrule\n\\end{tabular}\n")

    write("numbers.tex", "% Generated by code/08_make_tables.py -- do not edit by hand.\n" +
          "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(num.items())) + "\n")
    print(f"Wrote {len(list(OUT.glob('*.tex')))} files to {OUT}/ ({len(num)} numbers)")


if __name__ == "__main__":
    main()

"""Stage 7: every figure used in the paper (written to figures/)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from helpers import ensure_dirs, load_config, zscore

LABELS = {"sector": "Same sector", "cluster_kmeans": "PCA + k-means", "cluster_gmm": "PCA + GMM",
          "logistic_regression": "Logistic regression", "random_forest": "Random forest",
          "mlp_small": "Neural network (MLP)", "benchmark_trade_all": "Trade every signal"}
COLORS = {"sector": "#7f7f7f", "cluster_kmeans": "#1f77b4", "cluster_gmm": "#2ca02c",
          "logistic_regression": "#1f77b4", "random_forest": "#d62728", "mlp_small": "#9467bd",
          "benchmark_trade_all": "#000000"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 100, "savefig.dpi": 220})


def fig_spread_example(prices: pd.DataFrame, events: pd.DataFrame, pairs: pd.DataFrame, out: Path) -> None:
    """Figure 1: one real pair, its z-score in the trading window, entries and the +-2 bands."""
    ev = events[events["label_converged_20d"] == 1]
    counts = ev.groupby(["window_id", "selection_method", "ticker_a", "ticker_b"]).size()
    window_id, method, a, b = counts.sort_values(ascending=False).index[0]
    row = pairs[(pairs.window_id == window_id) & (pairs.selection_method == method)
                & (pairs.ticker_a == a) & (pairs.ticker_b == b)].iloc[0]
    seg = prices.loc[row.trading_start:row.trading_end, [a, b]].dropna()
    z = zscore(np.log(seg[a]) - row.alpha - row.beta * np.log(seg[b]), row.spread_mean, row.spread_std)
    pe = events[(events.window_id == window_id) & (events.selection_method == method)
                & (events.ticker_a == a) & (events.ticker_b == b)]
    fig, ax = plt.subplots(figsize=(5.6, 2.4))
    ax.plot(z.index, z.values, color="#1f77b4", lw=1.2)
    for lvl, ls in [(2, "--"), (-2, "--"), (0, ":")]:
        ax.axhline(lvl, color="#d62728" if lvl else "black", ls=ls, lw=0.8)
    ax.scatter(pd.to_datetime(pe["date"]), pe["z_entry_value"], color="#d62728", zorder=3, s=18, label="entry ($|z|>2$)")
    ax.set_ylabel("z-score of the spread")
    ax.set_title(f"{a} vs {b}, trading window {pd.Timestamp(row.trading_start).date()} to "
                 f"{pd.Timestamp(row.trading_end).date()}", fontsize=8)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def main() -> None:
    cfg = load_config()
    raw = Path(cfg["paths"]["raw_dir"])
    processed = Path(cfg["paths"]["processed_dir"])
    models = Path(cfg["paths"]["models_dir"])
    reports = Path(cfg["paths"]["reports_dir"])
    figures = Path(cfg["paths"]["figures_dir"])
    ensure_dirs([figures])

    prices = pd.read_csv(raw / "prices_adj_close.csv", index_col=0, parse_dates=True).sort_index()
    pairs = pd.read_csv(processed / "selected_pairs.csv", parse_dates=["trading_start", "trading_end"])
    events = pd.read_csv(processed / "events_labeled.csv", parse_dates=["date"])
    fig_spread_example(prices, events, pairs, figures / "fig_01_spread_example.png")

    # Figure 2: persistence per window (main run) and across clustering seeds.
    pp = pd.read_csv(processed / "pair_persistence.csv")
    seeds = pd.read_csv(processed / "cluster_seed_persistence.csv")
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.6), gridspec_kw={"width_ratios": [1.1, 1]})
    order = ["sector", "cluster_kmeans", "cluster_gmm"]
    data = [pp.loc[pp.selection_method == m, "persistence_rate"].values for m in order]
    axes[0].boxplot(data, widths=0.5, medianprops={"color": "black"})
    axes[0].set_xticks([1, 2, 3], [LABELS[m] for m in order], fontsize=7)
    axes[0].set_ylabel("share still cointegrated\nin the next window")
    axes[0].set_title("(a) per window, main run (seed 42)", fontsize=8)
    sector_mean = pp.loc[pp.selection_method == "sector", "persistence_rate"].mean()
    by_seed = seeds.groupby(["selection_method", "seed"])["persistence_rate"].mean().reset_index()
    for i, m in enumerate(["cluster_kmeans", "cluster_gmm"]):
        v = by_seed.loc[by_seed.selection_method == m, "persistence_rate"].values
        jitter = np.linspace(-0.12, 0.12, len(v))
        axes[1].scatter(np.full(len(v), i) + jitter, v, color=COLORS[m], s=14, alpha=0.8)
    axes[1].axhline(sector_mean, color=COLORS["sector"], ls="--", lw=1, label="same sector")
    axes[1].set_xticks([0, 1], [LABELS["cluster_kmeans"], LABELS["cluster_gmm"]], fontsize=7)
    axes[1].set_xlim(-0.5, 1.5)
    axes[1].set_ylabel("mean persistence over windows")
    axes[1].set_title(f"(b) {by_seed.seed.nunique()} clustering seeds", fontsize=8)
    axes[1].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(figures / "fig_02_persistence.png")
    plt.close(fig)

    # Figure 3: out-of-sample AUC per test year.
    cv = pd.read_csv(models / "cv_scores.csv")
    fig, ax = plt.subplots(figsize=(5.6, 2.5))
    for m, g in cv.groupby("model"):
        ax.plot(g["test_year"], g["auc"], marker="o", ms=3, lw=1, color=COLORS[m], label=LABELS[m])
    ax.axhline(0.5, color="black", ls=":", lw=0.8)
    ax.set_xlabel("test year")
    ax.set_ylabel("out-of-sample AUC")
    ax.legend(frameon=False, fontsize=7, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    fig.savefig(figures / "fig_03_auc_by_year.png")
    plt.close(fig)

    # Figure 4: average net return per trade against transaction costs.
    tc = pd.read_csv(reports / "trading_comparison.csv")
    fig, ax = plt.subplots(figsize=(5.0, 2.6))
    for s, g in tc.groupby("strategy"):
        key = s.replace("challenger_", "")
        lab = LABELS[key] if s == "benchmark_trade_all" else f"filter: {LABELS[key]}"
        ax.plot(g["cost_bps_side"], 100 * g["avg_net_return_trade"], marker="o", ms=3, color=COLORS[key],
                lw=2 if s == "benchmark_trade_all" else 1, label=lab)
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xticks(cfg["trading"]["cost_bps_per_side"])
    ax.set_xlabel("transaction cost (bp per side)")
    ax.set_ylabel("average net return per trade (%)")
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(figures / "fig_04_return_vs_cost.png")
    plt.close(fig)
    print(f"Figures saved to {figures}/")


if __name__ == "__main__":
    main()

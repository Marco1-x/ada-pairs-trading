"""Stage 6: trading simulation net of transaction costs.

Only events with an out-of-sample prediction (test years of the walk-forward) are used,
for both strategies, so the benchmark and the challenger trade the same period:
  * benchmark_trade_all  : trade every divergence;
  * challenger_<model>   : trade a divergence only if the model's out-of-sample probability
                           of convergence is at least the training-set convergence rate.
Each trade opens at the first close with |z| > 2 and closes at convergence or after 20 trading
days. Costs are charged on four sides (both legs, entry and exit).

The "per-trade Sharpe" is mean/std of trade returns times sqrt(252). Trades overlap and last
up to 20 days, so it is a descriptive ratio, not the Sharpe ratio of an investable portfolio.

Outputs: reports/trading_comparison.csv, reports/trade_log.csv, reports/filter_difference.csv
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from helpers import ensure_dirs, load_config, max_drawdown, sharpe_ratio

MODELS = ["logistic_regression", "random_forest", "mlp_small"]


def summarize(df: pd.DataFrame, name: str, cost: float) -> dict:
    r = df["net_return"]
    equity = (1 + r).cumprod()
    return {
        "strategy": name,
        "cost_bps_side": cost,
        "trades": int(len(df)),
        "hit_rate": float((r > 0).mean()) if len(df) else np.nan,
        "avg_net_return_trade": float(r.mean()) if len(df) else np.nan,
        "std_net_return_trade": float(r.std(ddof=1)) if len(df) > 1 else np.nan,
        "per_trade_sharpe": float(sharpe_ratio(r)) if len(df) > 1 else np.nan,
        "max_drawdown_sequential": float(max_drawdown(equity)) if len(df) else np.nan,
        "avg_holding_days": float(df["days_to_convergence"].mean()) if len(df) else np.nan,
    }


def main() -> None:
    cfg = load_config()
    processed_dir = Path(cfg["paths"]["processed_dir"])
    models_dir = Path(cfg["paths"]["models_dir"])
    reports_dir = Path(cfg["paths"]["reports_dir"])
    ensure_dirs([reports_dir])

    events = pd.read_csv(processed_dir / "events_with_predictions.csv", parse_dates=["date"])
    events = events[events["pred_prob_converged"].notna()].sort_values("date").copy()
    best = pd.read_csv(models_dir / "best_model.csv").loc[0, "best_model"]

    rows, logs, diffs = [], [], []
    for c in cfg["trading"]["cost_bps_per_side"]:
        tmp = events.copy()
        tmp["net_return"] = tmp["gross_return"] - 4.0 * c / 10000.0
        strategies = {"benchmark_trade_all": tmp}
        for mname in MODELS:
            strategies[f"challenger_{mname}"] = tmp[tmp[f"prob_oos_{mname}"] >= tmp["prob_threshold"]]
        for sname, df in strategies.items():
            rows.append(summarize(df, sname, c))
            part = df[["date", "ticker_a", "ticker_b", "selection_method", "days_to_convergence",
                       "gross_return", "net_return", "label_converged_20d"]].copy()
            part["strategy"], part["cost_bps_side"] = sname, c
            logs.append(part)
    # Does the filter pick better trades than the ones it skips? Costs are the same for every
    # trade, so the test is run on gross returns (Welch two-sample t-test).
    for mname in MODELS:
        traded = events[f"prob_oos_{mname}"] >= events["prob_threshold"]
        a, b = events.loc[traded, "gross_return"], events.loc[~traded, "gross_return"]
        t, p = stats.ttest_ind(a, b, equal_var=False)
        diffs.append({"model": mname, "mean_gross_traded": a.mean(), "mean_gross_skipped": b.mean(),
                      "n_traded": len(a), "n_skipped": len(b), "welch_t": t, "p_value": p})

    out = pd.DataFrame(rows)
    out["is_best_model"] = out["strategy"].eq(f"challenger_{best}")
    out.to_csv(reports_dir / "trading_comparison.csv", index=False)
    pd.concat(logs, ignore_index=True).to_csv(reports_dir / "trade_log.csv", index=False)
    pd.DataFrame(diffs).to_csv(reports_dir / "filter_difference.csv", index=False)
    print(out.round(4).to_string(index=False))
    print(pd.DataFrame(diffs).round(4).to_string(index=False))


if __name__ == "__main__":
    main()

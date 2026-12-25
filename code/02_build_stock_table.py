from __future__ import annotations

from pathlib import Path

import pandas as pd

from helpers import ensure_dirs, load_config


def main() -> None:
    cfg = load_config()
    raw_dir = Path(cfg["paths"]["raw_dir"])
    processed_dir = Path(cfg["paths"]["processed_dir"])
    ensure_dirs([processed_dir])

    prices = pd.read_csv(raw_dir / "prices_adj_close.csv", index_col=0, parse_dates=True)
    sectors = pd.read_csv(raw_dir / "sectors.csv")
    coverage = pd.read_csv(raw_dir / "coverage_report.csv")

    full_history_threshold = cfg["data"]["min_coverage_ratio"]
    universe = []
    for ticker in prices.columns:
        s = prices[ticker].dropna()
        first_date = s.index.min() if not s.empty else pd.NaT
        last_date = s.index.max() if not s.empty else pd.NaT
        non_null = int(s.notna().sum())
        coverage_ratio = non_null / len(prices.index) if len(prices.index) > 0 else 0.0
        status = "full_history" if coverage_ratio >= full_history_threshold else "partial_history"
        universe.append(
            {
                "ticker": ticker,
                "first_date": first_date,
                "last_date": last_date,
                "non_null_points": non_null,
                "coverage_ratio": coverage_ratio,
                "status": status,
            }
        )

    stock_table = pd.DataFrame(universe)
    stock_table = stock_table.merge(sectors, on="ticker", how="left")
    stock_table = stock_table.merge(
        coverage[["ticker", "coverage_ratio"]].rename(columns={"coverage_ratio": "coverage_ratio_raw"}),
        on="ticker",
        how="left",
    )
    stock_table = stock_table.sort_values("ticker")
    stock_table.to_csv(processed_dir / "stocks.csv", index=False)

    stats = {
        "tickers_with_data": int(stock_table.shape[0]),
        "full_history_count": int((stock_table["status"] == "full_history").sum()),
        "partial_history_count": int((stock_table["status"] == "partial_history").sum()),
        "start_date": str(prices.index.min().date()) if len(prices.index) else None,
        "end_date": str(prices.index.max().date()) if len(prices.index) else None,
        "trading_days": int(len(prices.index)),
    }
    pd.DataFrame([stats]).to_csv(processed_dir / "data_summary.csv", index=False)
    print(stats)


if __name__ == "__main__":
    main()

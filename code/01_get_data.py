from __future__ import annotations

from pathlib import Path

import pandas as pd
import yfinance as yf

from helpers import ensure_dirs, load_config


def main() -> None:
    cfg = load_config()
    raw_dir = Path(cfg["paths"]["raw_dir"])
    ensure_dirs([raw_dir])

    tickers_path = Path(cfg["data"]["tickers_file"])
    tickers_df = pd.read_csv(tickers_path)
    tickers = tickers_df["ticker"].dropna().astype(str).unique().tolist()

    start = cfg["project"]["start_date"]
    end = cfg["project"]["end_date"]
    field = cfg["project"]["prices_field"]

    data = yf.download(
        tickers=tickers,
        start=start,
        end=end,
        auto_adjust=False,
        group_by="ticker",
        progress=True,
        threads=True,
    )

    prices = pd.DataFrame()
    sectors_rows = []
    coverage_rows = []

    for t in tickers:
        try:
            s = data[t][field].copy()
        except Exception:
            continue
        if s.dropna().empty:
            continue
        prices[t] = s

        info = {}
        try:
            info = yf.Ticker(t).info
        except Exception:
            info = {}
        sectors_rows.append(
            {
                "ticker": t,
                "shortName": info.get("shortName"),
                "sector": info.get("sector"),
                "industry": info.get("industry"),
                "country": info.get("country"),
                "currency": info.get("currency"),
            }
        )
        coverage_rows.append(
            {
                "ticker": t,
                "first_date": s.dropna().index.min(),
                "last_date": s.dropna().index.max(),
                "non_null_points": int(s.notna().sum()),
            }
        )

    prices = prices.sort_index()
    prices.to_csv(raw_dir / "prices_adj_close.csv", index=True)

    sectors = pd.DataFrame(sectors_rows).sort_values("ticker")
    sectors.to_csv(raw_dir / "sectors.csv", index=False)

    coverage = pd.DataFrame(coverage_rows).sort_values("ticker")
    if not coverage.empty:
        coverage["calendar_points"] = len(prices.index)
        coverage["coverage_ratio"] = coverage["non_null_points"] / coverage["calendar_points"]
    coverage.to_csv(raw_dir / "coverage_report.csv", index=False)

    print(f"Tickers requested: {len(tickers)}")
    print(f"Tickers with data: {prices.shape[1]}")
    print(f"Trading days: {prices.shape[0]}")


if __name__ == "__main__":
    main()

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from helpers import ensure_dirs, load_config, log_returns, zscore


def first_crossing(series: pd.Series, threshold: float) -> pd.Series:
    above = series.abs() > threshold
    prev = above.shift(1, fill_value=False)
    return above & (~prev)


def convergence_mask(future: pd.Series, entry_z: float, close_band: float = 0.25) -> pd.Series:
    # In daily data, waiting for an exact z=0 hit is unrealistic.
    # Convergence is counted when the spread crosses zero or re-enters a narrow band around zero.
    if future.empty:
        return pd.Series(dtype=bool)
    crossed_zero = np.sign(entry_z) != np.sign(future)
    near_zero = future.abs() <= close_band
    return crossed_zero | near_zero


def main() -> None:
    cfg = load_config()
    raw_dir = Path(cfg["paths"]["raw_dir"])
    processed_dir = Path(cfg["paths"]["processed_dir"])
    ensure_dirs([processed_dir])

    prices = pd.read_csv(raw_dir / "prices_adj_close.csv", index_col=0, parse_dates=True).sort_index()
    selected_pairs = pd.read_csv(processed_dir / "selected_pairs.csv", parse_dates=["trading_start", "trading_end", "formation_start", "formation_end"])
    sectors = pd.read_csv(raw_dir / "sectors.csv")
    sector_map = dict(zip(sectors["ticker"], sectors["sector"]))
    rets = log_returns(prices)

    horizon = int(cfg["windows"]["label_horizon_days"])
    z_entry = float(cfg["pairs"]["z_entry"])
    roll_vol = int(cfg["features"]["rolling_vol_days"])
    roll_corr = int(cfg["features"]["rolling_corr_days"])

    events = []
    for row in selected_pairs.itertuples(index=False):
        a, b = row.ticker_a, row.ticker_b
        t_start, t_end = row.trading_start, row.trading_end
        alpha, beta = row.alpha, row.beta
        mu_s, sd_s = row.spread_mean, row.spread_std
        if a not in prices.columns or b not in prices.columns:
            continue
        segment = prices.loc[t_start:t_end, [a, b]].dropna()
        if segment.shape[0] < horizon + 1 or sd_s == 0:
            continue

        spread = np.log(segment[a]) - alpha - beta * np.log(segment[b])
        z = zscore(spread, mu_s, sd_s).dropna()
        starts = first_crossing(z, z_entry)

        for dt in z.index[starts]:
            future = z.loc[dt:].iloc[1 : horizon + 1]
            conv_mask = convergence_mask(future, entry_z=float(z.loc[dt]), close_band=float(cfg["pairs"]["convergence_band"]))
            converged = int(conv_mask.any())
            days_to_conv = int(np.argmax(conv_mask.values) + 1) if converged else horizon

            ia = rets[a].rolling(roll_vol).std().loc[dt]
            ib = rets[b].rolling(roll_vol).std().loc[dt]
            corr = rets[a].rolling(roll_corr).corr(rets[b]).loc[dt]
            mkt_vol = rets.mean(axis=1).rolling(roll_vol).std().loc[dt]
            same_sector = int(sector_map.get(a) == sector_map.get(b))

            # Holding-period gross return with hedge ratio:
            # if z>0, short A / long beta B; if z<0, long A / short beta B.
            exit_idx = min(days_to_conv, len(segment.loc[dt:]) - 1)
            exit_dt = segment.loc[dt:].index[exit_idx]
            pa0, pb0 = float(segment.loc[dt, a]), float(segment.loc[dt, b])
            pa1, pb1 = float(segment.loc[exit_dt, a]), float(segment.loc[exit_dt, b])
            if pa0 <= 0 or pb0 <= 0:
                continue
            r_a = (pa1 / pa0) - 1.0
            r_b = (pb1 / pb0) - 1.0
            sign = -1.0 if float(z.loc[dt]) > 0 else 1.0
            # Dollar-neutral-ish weights: 1 on A, beta on B, then normalize by total gross exposure.
            w_a = sign
            w_b = -sign * float(beta)
            gross_exposure = abs(w_a) + abs(w_b)
            if gross_exposure == 0:
                continue
            gross_return = (w_a * r_a + w_b * r_b) / gross_exposure

            events.append(
                {
                    "date": dt,
                    "exit_date": exit_dt,
                    "window_id": row.window_id,
                    "selection_method": row.selection_method,
                    "ticker_a": a,
                    "ticker_b": b,
                    "alpha": float(alpha),
                    "beta": float(beta),
                    "z_entry_value": float(z.loc[dt]),
                    "abs_z": float(abs(z.loc[dt])),
                    "spread_std_form": float(sd_s),
                    "half_life_form": float(row.half_life),
                    "adf_pvalue_form": float(row.adf_pvalue),
                    "vol_a_20d": float(ia) if pd.notna(ia) else np.nan,
                    "vol_b_20d": float(ib) if pd.notna(ib) else np.nan,
                    "corr_20d": float(corr) if pd.notna(corr) else np.nan,
                    "market_vol_20d": float(mkt_vol) if pd.notna(mkt_vol) else np.nan,
                    "same_sector": same_sector,
                    "label_converged_20d": converged,
                    "days_to_convergence": days_to_conv,
                    "gross_return": float(gross_return),
                }
            )

    events_df = pd.DataFrame(events).sort_values("date") if events else pd.DataFrame()
    events_df.to_csv(processed_dir / "events_labeled.csv", index=False)

    if events_df.empty:
        print("No events generated.")
        return

    events_df.groupby("selection_method")["label_converged_20d"].agg(["count", "mean"]).to_csv(
        processed_dir / "events_summary.csv", index=True
    )
    print(f"Saved {len(events_df)} labeled events.")


if __name__ == "__main__":
    main()

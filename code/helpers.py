from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd
import yaml
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from statsmodels.regression.linear_model import OLS
from statsmodels.tools.tools import add_constant
from statsmodels.tsa.stattools import adfuller
from statsmodels.stats.multitest import multipletests


@dataclass
class PairStats:
    ticker_a: str
    ticker_b: str
    alpha: float
    beta: float
    adf_pvalue: float
    adf_stat: float
    half_life: float
    spread_mean: float
    spread_std: float


def load_config(config_path: str | Path = "config.yaml") -> Dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_dirs(paths: Iterable[str | Path]) -> None:
    for p in paths:
        Path(p).mkdir(parents=True, exist_ok=True)


def save_json(path: str | Path, data: Dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=True)


def log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return np.log(prices).diff().replace([np.inf, -np.inf], np.nan)


def make_windows(index: pd.DatetimeIndex, formation_days: int, trading_days: int, step_days: int) -> List[Tuple[pd.Timestamp, ...]]:
    windows: List[Tuple[pd.Timestamp, ...]] = []
    n = len(index)
    i = 0
    while True:
        f_end = i + formation_days - 1
        t_start = f_end + 1
        t_end = t_start + trading_days - 1
        if t_end >= n:
            break
        windows.append((index[i], index[f_end], index[t_start], index[t_end]))
        i += step_days
    return windows


def engle_granger(y: pd.Series, x: pd.Series) -> PairStats | None:
    aligned = pd.concat([y, x], axis=1).dropna()
    if aligned.shape[0] < 60:
        return None

    yy = aligned.iloc[:, 0]
    xx = aligned.iloc[:, 1]
    model = OLS(yy, add_constant(xx)).fit()
    alpha = float(model.params.iloc[0])
    beta = float(model.params.iloc[1])
    spread = yy - alpha - beta * xx

    if spread.std(ddof=0) == 0:
        return None

    adf_stat, adf_p, *_ = adfuller(spread, autolag="AIC")  # note: standard ADF p-values (see paper, Sec. 4)
    hl = half_life(spread)
    return PairStats(
        ticker_a=str(yy.name),
        ticker_b=str(xx.name),
        alpha=alpha,
        beta=beta,
        adf_pvalue=float(adf_p),
        adf_stat=float(adf_stat),
        half_life=float(hl),
        spread_mean=float(spread.mean()),
        spread_std=float(spread.std(ddof=0)),
    )


def half_life(spread: pd.Series) -> float:
    s = spread.dropna()
    lagged = s.shift(1).dropna()
    delta = s.diff().dropna()
    aligned = pd.concat([delta, lagged], axis=1).dropna()
    if aligned.shape[0] < 20:
        return np.nan
    y = aligned.iloc[:, 0]
    x = aligned.iloc[:, 1]
    model = OLS(y, add_constant(x)).fit()
    lam = model.params.iloc[1]
    if np.isclose(lam, 0.0):
        return np.inf
    val = -np.log(2) / lam
    if val <= 0:
        return np.inf
    return float(val)


def fdr_filter(df: pd.DataFrame, alpha: float) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    rej, p_adj, *_ = multipletests(df["adf_pvalue"].values, alpha=alpha, method="fdr_bh")
    out = df.copy()
    out["pvalue_fdr"] = p_adj
    out["is_significant"] = rej
    return out[out["is_significant"]].copy()


def choose_clusters(features: pd.DataFrame, min_k: int = 2, max_k: int = 10, seed: int = 42) -> int:
    max_k = min(max_k, max(min_k, features.shape[0] - 1))
    if max_k <= min_k:
        return min_k

    best_k = min_k
    best_score = -np.inf
    for k in range(min_k, max_k + 1):
        km = KMeans(n_clusters=k, random_state=seed, n_init=10)
        labels = km.fit_predict(features)
        if len(np.unique(labels)) < 2:
            continue
        score = silhouette_score(features, labels)
        if score > best_score:
            best_score = score
            best_k = k
    return best_k


def pca_cluster(returns_window: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    r = returns_window.dropna(axis=1, how="any")
    if r.shape[1] < 4:
        return pd.DataFrame(columns=["ticker", "cluster_kmeans", "cluster_gmm"])

    x = r.values
    x = (x - x.mean(axis=0)) / x.std(axis=0, ddof=0)
    x = np.nan_to_num(x)
    pca = PCA(n_components=min(6, x.shape[1], x.shape[0]))
    comps = pca.fit_transform(x)
    stock_loadings = pd.DataFrame(
        pca.components_.T,
        index=r.columns,
        columns=[f"pc{i+1}" for i in range(pca.components_.shape[0])],
    )
    k = choose_clusters(stock_loadings, min_k=2, max_k=min(10, len(stock_loadings) - 1), seed=seed)
    km = KMeans(n_clusters=k, random_state=seed, n_init=10).fit(stock_loadings)
    gmm = GaussianMixture(n_components=k, random_state=seed).fit(stock_loadings)
    return pd.DataFrame(
        {
            "ticker": stock_loadings.index,
            "cluster_kmeans": km.labels_,
            "cluster_gmm": gmm.predict(stock_loadings),
        }
    )


def pairwise(items: Sequence[str]) -> List[Tuple[str, str]]:
    out: List[Tuple[str, str]] = []
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            out.append((items[i], items[j]))
    return out


def zscore(series: pd.Series, mu: float, sigma: float) -> pd.Series:
    if sigma == 0:
        return pd.Series(index=series.index, data=np.nan)
    return (series - mu) / sigma


def sharpe_ratio(returns: pd.Series, annualization: int = 252) -> float:
    r = returns.dropna()
    if r.empty or np.isclose(r.std(ddof=0), 0.0):
        return np.nan
    return float(np.sqrt(annualization) * r.mean() / r.std(ddof=0))


def max_drawdown(equity_curve: pd.Series) -> float:
    if equity_curve.empty:
        return np.nan
    running_max = equity_curve.cummax()
    dd = equity_curve / running_max - 1.0
    return float(dd.min())


# ---------------------------------------------------------------------------
# Pair selection for one rolling window (used by 03_pairs.py and
# 03b_cluster_robustness.py, so it lives here rather than being copied).
# ---------------------------------------------------------------------------

MAX_CANDIDATES_PER_METHOD = 120


def candidate_pairs_sector(sectors: pd.DataFrame, available: set) -> List[Tuple[str, str]]:
    pairs: List[Tuple[str, str]] = []
    for _, g in sectors.groupby("sector", dropna=True):
        names = [t for t in g["ticker"].astype(str).tolist() if t in available]
        pairs.extend(pairwise(names))
    return pairs


def candidate_pairs_cluster(cluster_df: pd.DataFrame, col: str = "cluster_kmeans") -> List[Tuple[str, str]]:
    pairs: List[Tuple[str, str]] = []
    for _, g in cluster_df.groupby(col):
        pairs.extend(pairwise(g["ticker"].astype(str).tolist()))
    return pairs


def prefilter_pairs_by_correlation(returns_window: pd.DataFrame, candidates: List[Tuple[str, str]],
                                   max_candidates: int = MAX_CANDIDATES_PER_METHOD) -> List[Tuple[str, str]]:
    """Keep the `max_candidates` candidate pairs with the highest absolute return correlation."""
    corr = returns_window.corr()
    scored = []
    for a, b in candidates:
        if a not in corr.index or b not in corr.columns:
            continue
        val = corr.loc[a, b]
        if pd.isna(val):
            continue
        scored.append((a, b, abs(float(val))))
    scored.sort(key=lambda x: x[2], reverse=True)
    return [(a, b) for a, b, _ in scored[:max_candidates]]


def compute_pair_tests(logp: pd.DataFrame, candidates: List[Tuple[str, str]]) -> pd.DataFrame:
    rows = []
    for a, b in candidates:
        if a not in logp.columns or b not in logp.columns:
            continue
        result = engle_granger(logp[a], logp[b])
        if result is not None:
            rows.append(result.__dict__)
    return pd.DataFrame(rows)


def select_and_test(method: str, candidates, form_rets: pd.DataFrame, form_logp: pd.DataFrame,
                    logp: pd.DataFrame, t_start, t_end, cfg: Dict):
    """Prefilter -> Engle-Granger -> Benjamini-Hochberg -> half-life band, then re-test each
    kept pair on the following trading window (persistence). Returns (kept_pairs, summary_row)."""
    alpha_fdr = cfg["pairs"]["alpha_fdr"]
    cand = prefilter_pairs_by_correlation(form_rets, candidates)
    if not cand:
        return None, None
    tests = compute_pair_tests(form_logp, cand)
    if tests.empty:
        return None, None
    tests = fdr_filter(tests, alpha=alpha_fdr)
    tests = tests[(tests["half_life"] >= cfg["pairs"]["half_life_min"]) &
                  (tests["half_life"] <= cfg["pairs"]["half_life_max"])].copy()
    if tests.empty:
        return None, None
    persist_ok = 0
    for row in tests.itertuples(index=False):
        segment = logp.loc[t_start:t_end, [row.ticker_a, row.ticker_b]].dropna()
        if segment.shape[0] < 60:
            continue
        follow = engle_granger(segment[row.ticker_a], segment[row.ticker_b])
        if follow is not None and follow.adf_pvalue <= alpha_fdr:
            persist_ok += 1
    summary = {
        "selection_method": method,
        "candidate_pairs_tested": int(len(cand)),
        "pairs_kept": int(len(tests)),
        "pairs_persistent_next_window": int(persist_ok),
        "persistence_rate": float(persist_ok / len(tests)),
    }
    return tests, summary


def window_inputs(prices: pd.DataFrame, logp: pd.DataFrame, returns: pd.DataFrame, f_start, f_end):
    """Formation-window inputs: only stocks with a complete price history in the window."""
    form_prices = prices.loc[f_start:f_end]
    avail = list(form_prices.columns[form_prices.notna().all(axis=0)])
    form_rets = returns.loc[f_start:f_end].dropna(how="all")[avail].dropna(axis=1, how="any")
    return form_rets, logp.loc[f_start:f_end], len(avail)

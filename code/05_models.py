"""Stage 5: predict whether a divergence converges within 20 trading days.

Walk-forward validation by calendar year: each test year is predicted by models trained only
on earlier years (expanding window). Training events whose exit date falls within
`embargo_days` of the test year are dropped, so no training label uses test-period prices.

Only these out-of-sample probabilities are passed to the trading stage. The trading
threshold of each fold is the convergence rate of its own training set: an event is traded
when the model thinks it is more likely than average to converge. No threshold is tuned on
test data.

Outputs: models/cv_scores.csv, models/model_summary.csv, models/best_model.csv,
         models/threshold_scan_oos.csv (ex-post diagnostic only),
         data/processed/events_with_predictions.csv
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from helpers import ensure_dirs, load_config

FEATURES = [
    "abs_z",
    "spread_std_form",
    "half_life_form",
    "adf_pvalue_form",
    "vol_a_20d",
    "vol_b_20d",
    "corr_20d",
    "market_vol_20d",
    "same_sector",
]
TARGET = "label_converged_20d"


def time_folds(events: pd.DataFrame, min_train_years: int, embargo_days: int) -> list[tuple[int, pd.Index, pd.Index]]:
    years = sorted(events["date"].dt.year.unique().tolist())
    folds = []
    for i in range(min_train_years, len(years)):
        test_year = years[i]
        test_start = pd.Timestamp(year=test_year, month=1, day=1)
        train_mask = (events["date"].dt.year < test_year) & (
            events["exit_date"] < test_start - pd.Timedelta(days=embargo_days))
        test_mask = events["date"].dt.year == test_year
        tr, te = events.index[train_mask], events.index[test_mask]
        if len(tr) > 50 and len(te) > 20:
            folds.append((test_year, tr, te))
    return folds


def make_models(seed: int, rf_cfg: dict) -> dict:
    return {
        "logistic_regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=seed)),
        ]),
        "random_forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(n_estimators=rf_cfg["n_estimators"], max_depth=rf_cfg["max_depth"],
                                           min_samples_leaf=rf_cfg["min_samples_leaf"], random_state=seed)),
        ]),
        "mlp_small": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=1000, random_state=seed)),
        ]),
    }


def main() -> None:
    cfg = load_config()
    processed_dir = Path(cfg["paths"]["processed_dir"])
    models_dir = Path(cfg["paths"]["models_dir"])
    ensure_dirs([models_dir])

    events = pd.read_csv(processed_dir / "events_labeled.csv", parse_dates=["date", "exit_date"])
    events = events.dropna(subset=[TARGET]).reset_index(drop=True)
    X, y = events[FEATURES], events[TARGET].astype(int)
    folds = time_folds(events, cfg["models"]["min_train_years"], cfg["models"]["embargo_days"])
    models = make_models(cfg["project"]["seed"], cfg["models"]["random_forest"])

    score_rows = []
    oos = {name: pd.Series(np.nan, index=events.index) for name in models}
    fold_of = pd.Series(np.nan, index=events.index)
    thr_of = pd.Series(np.nan, index=events.index)
    for test_year, tr, te in folds:
        base_rate = float(y.loc[tr].mean())
        fold_of.loc[te] = test_year
        thr_of.loc[te] = base_rate
        for name, model in models.items():
            model.fit(X.loc[tr], y.loc[tr])
            prob = model.predict_proba(X.loc[te])[:, 1]
            oos[name].loc[te] = prob
            pred = (prob >= base_rate).astype(int)
            yte = y.loc[te]
            score_rows.append({
                "model": name,
                "test_year": test_year,
                "train_n": int(len(tr)),
                "test_n": int(len(te)),
                "test_base_rate": float(yte.mean()),
                "auc": float(roc_auc_score(yte, prob)) if yte.nunique() > 1 else np.nan,
                "accuracy": float(accuracy_score(yte, pred)),
                "precision": float(precision_score(yte, pred, zero_division=0)),
                "recall": float(recall_score(yte, pred, zero_division=0)),
                "share_traded": float(pred.mean()),
            })

    scores = pd.DataFrame(score_rows)
    scores.to_csv(models_dir / "cv_scores.csv", index=False)
    summary = scores.groupby("model").agg(
        auc_mean=("auc", "mean"), auc_std=("auc", "std"),
        folds_auc_above_half=("auc", lambda a: int((a > 0.5).sum())), folds=("auc", "size"),
        accuracy=("accuracy", "mean"), precision=("precision", "mean"), recall=("recall", "mean"),
        share_traded=("share_traded", "mean"),
    ).reset_index().sort_values("auc_mean", ascending=False)
    summary.to_csv(models_dir / "model_summary.csv", index=False)

    # The model used for trading is chosen by mean AUC across folds. This choice uses all folds,
    # which is acknowledged in the paper; reports/trading_comparison.csv also lists every model.
    best = str(summary.iloc[0]["model"])
    pd.DataFrame([{"best_model": best}]).to_csv(models_dir / "best_model.csv", index=False)

    out = events.copy()
    for name in models:
        out[f"prob_oos_{name}"] = oos[name]
    out["pred_prob_converged"] = oos[best]
    out["test_year"] = fold_of
    out["prob_threshold"] = thr_of
    out.to_csv(processed_dir / "events_with_predictions.csv", index=False)

    # Ex-post diagnostic (not used for trading): how precision/recall move with the threshold.
    m = out["pred_prob_converged"].notna()
    rows = []
    for t in np.round(np.linspace(0.10, 0.50, 17), 3):
        pred = (out.loc[m, "pred_prob_converged"] >= t).astype(int)
        yy = out.loc[m, TARGET]
        rows.append({"threshold": t, "predicted_trades": int(pred.sum()),
                     "precision": precision_score(yy, pred, zero_division=0),
                     "recall": recall_score(yy, pred, zero_division=0),
                     "f1": f1_score(yy, pred, zero_division=0)})
    pd.DataFrame(rows).to_csv(models_dir / "threshold_scan_oos.csv", index=False)

    print(summary.round(3).to_string(index=False))
    print(f"Model used for trading: {best}; out-of-sample events: {int(m.sum())} of {len(out)}")


if __name__ == "__main__":
    main()

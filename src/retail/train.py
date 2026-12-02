"""Train, compare and evaluate models.

    python -m retail.train            # full run: raw data -> metrics.json + saved model

Steps (each is also a function the notebooks call):
  prepare_data()        raw -> clean transactions -> customer table -> train/test files
  run_cv_comparison()   baselines + Ridge / RandomForest / HistGradientBoosting, raw and log
                        target, tuned with 5-fold RandomizedSearchCV on the TRAINING set only
  final_evaluation()    the chosen model is scored ONCE on the test set
  feature_importance()  permutation importance of that same model on the test set
  save_model()          joblib pipeline + models/metadata.json
"""
from __future__ import annotations

import json
import time

import joblib
import numpy as np
import pandas as pd
import sklearn
from scipy.stats import loguniform
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, RandomizedSearchCV, cross_validate

from retail.config import (CLEAN_FILE, CUSTOMERS_ALL_FILE, CV_FOLDS, DATA_INTERIM, DATA_PROCESSED,
                           HORIZON_DAYS, METADATA_FILE, METRICS_FILE, MODEL_FILE, MODELS,
                           RANDOM_STATE, TARGET, TEST_FILE, TRAIN_FILE, compute_cutoff, ensure_dirs)
from retail.evaluate import regression_metrics

SCORING = {"mae": "neg_mean_absolute_error", "rmse": "neg_root_mean_squared_error", "r2": "r2"}
N_ITER = 12
SELECTED_FILE = MODELS / "selected_model.joblib"
CV_RESULTS_FILE = METRICS_FILE.parent / "cv_results.csv"


# ---------------------------------------------------------------- metrics.json helpers
def update_metrics(section: str, value) -> None:
    """Write one section of reports/metrics.json, keeping the other sections."""
    METRICS_FILE.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(METRICS_FILE.read_text()) if METRICS_FILE.exists() else {}
    data[section] = value
    METRICS_FILE.write_text(json.dumps(data, indent=2, default=str))


def read_metrics() -> dict:
    return json.loads(METRICS_FILE.read_text())


# ---------------------------------------------------------------- baseline (b)
class LastPeriodRule(BaseEstimator, RegressorMixin):
    """Naive rule: spend in the next 90 days = spend in the last 90 days before the cutoff."""

    def __init__(self, column: str = "spend_last_90d"):
        self.column = column

    def fit(self, X, y=None):
        return self  # nothing to learn

    def predict(self, X):
        return np.asarray(X[self.column], dtype=float)


# ---------------------------------------------------------------- data
def prepare_data(verbose: bool = True) -> dict:
    """Run steps 1-4 from the raw file and save train/test. Returns key counts."""
    from retail.clean import clean_transactions
    from retail.data import load_raw
    from retail.features import build_customer_table, split_customers

    ensure_dirs()
    raw = load_raw()
    tx, log = clean_transactions(raw)
    DATA_INTERIM.mkdir(parents=True, exist_ok=True)
    tx.to_parquet(CLEAN_FILE, index=False)
    cutoff = compute_cutoff(tx["InvoiceDate"])
    table = build_customer_table(tx, cutoff)
    train, test = split_customers(table)
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    table.to_parquet(CUSTOMERS_ALL_FILE, index=False)
    train.to_parquet(TRAIN_FILE, index=False)
    test.to_parquet(TEST_FILE, index=False)
    info = {
        "raw_rows": len(raw), "clean_rows": len(tx),
        "cleaning_steps": [{k: e[k] for k in ("action", "rows_before", "rows_after", "rows_removed")}
                           for e in log],
        "cutoff": str(cutoff.date()), "horizon_days": HORIZON_DAYS,
        "customers": len(table), "train_customers": len(train), "test_customers": len(test),
        "share_zero_target": round(float((table[TARGET] == 0).mean()), 4),
    }
    update_metrics("data", info)
    if verbose:
        print(f"[data] {info['raw_rows']:,} raw rows -> {info['clean_rows']:,} clean rows -> "
              f"{info['customers']:,} customers (cutoff {info['cutoff']}); "
              f"train {len(train):,} / test {len(test):,}")
    return info


def load_train():
    from retail.features import split_xy
    return split_xy(pd.read_parquet(TRAIN_FILE))


def train_diagnostics() -> dict:
    """Numbers quoted from EDA (step 5) and the baseline investigation (step 7), training set only."""
    from scipy.stats import skew

    X, y = load_train()
    recency_band = pd.cut(X["recency_days"], [0, 30, 90, 180, 300], right=False)
    zero_by_band = y.eq(0).groupby(recency_band, observed=True).mean()
    corr = pd.concat([X.drop(columns="country"), y], axis=1).corr(method="spearman")[TARGET].drop(TARGET)
    big = y >= 10_000
    base_err = (y - X["spend_last_90d"]).abs()
    out = {
        "n": int(len(y)), "share_zero": float((y == 0).mean()),
        "target_mean": float(y.mean()), "target_median": float(y.median()), "target_max": float(y.max()),
        "skew_raw": float(skew(y)), "skew_log1p": float(skew(np.log1p(y))),
        "top1pct_share_of_spend": float(y.nlargest(int(len(y) * 0.01)).sum() / y.sum()),
        "spearman_with_target": corr.sort_values(key=abs, ascending=False).round(4).to_dict(),
        "share_zero_by_recency_band": {str(k): float(v) for k, v in zero_by_band.items()},
        "n_target_ge_10k": int(big.sum()),
        "share_of_baseline_abs_error_from_ge_10k": float(base_err[big].sum() / base_err.sum()),
        "total_target": float(y.sum()), "total_spend_last_90d": float(X["spend_last_90d"].sum()),
        "seasonal_change_vs_last_90d": float(y.sum() / X["spend_last_90d"].sum() - 1),
    }
    update_metrics("train_diagnostics", out)
    return out


# ---------------------------------------------------------------- model candidates
def candidates(X):
    """(name, estimator, log_target, hyperparameter distributions) for every tuned model."""
    from retail.pipeline import make_model, param_prefix

    specs = [
        ("Ridge", Ridge(), {"alpha": loguniform(1e-2, 1e3)}),
        ("RandomForest", RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1),
         {"n_estimators": [200, 400], "max_depth": [None, 6, 12], "min_samples_leaf": [1, 5, 10, 20],
          "max_features": [0.3, 0.6, 1.0]}),
        ("HistGradientBoosting", HistGradientBoostingRegressor(random_state=RANDOM_STATE),
         {"learning_rate": [0.03, 0.05, 0.1], "max_iter": [100, 200, 400],
          "max_leaf_nodes": [7, 15, 31], "min_samples_leaf": [10, 20, 50],
          "l2_regularization": [0.0, 1.0, 10.0]}),
    ]
    out = []
    for name, est, grid in specs:
        for log_target in (False, True):
            prefix = param_prefix(log_target)
            out.append((name + (" (log target)" if log_target else ""),
                        make_model(est, X, log_target=log_target),
                        log_target,
                        {prefix + k: v for k, v in grid.items()}))
    # Added after the step-7 investigation: MAE is our main metric, so also try a model trained
    # to minimise absolute error directly (it aims at the conditional median). Raw target only:
    # absolute error on log1p(y) would optimise a different quantity.
    hgb_mae = HistGradientBoostingRegressor(loss="absolute_error", random_state=RANDOM_STATE)
    out.append(("HistGradientBoosting (MAE loss)", make_model(hgb_mae, X), False,
                {param_prefix(False) + k: v for k, v in specs[2][2].items()}))
    return out


def _cv():
    return KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)


def _row(name, kind, cv_res, idx, est, X, y, params=None):
    tr = regression_metrics(y, est.predict(X))
    get = (lambda k: (cv_res[f"mean_test_{k}"][idx], cv_res[f"std_test_{k}"][idx])) if idx is not None \
        else (lambda k: (np.mean(cv_res[f"test_{k}"]), np.std(cv_res[f"test_{k}"])))
    mae, mae_sd = get("mae")
    rmse, _ = get("rmse")
    r2, _ = get("r2")
    return {"model": name, "kind": kind,
            "cv_mae": -mae, "cv_mae_std": mae_sd, "cv_rmse": -rmse, "cv_r2": r2,
            "train_mae": tr["mae"], "train_rmse": tr["rmse"], "train_r2": tr["r2"],
            "best_params": params or {}}


def run_cv_comparison(X, y, verbose: bool = True):
    """Baselines + tuned models, all with the same 5 folds of the TRAINING set."""
    rows, fitted = [], {}

    for name, est in [("Baseline: train median", DummyRegressor(strategy="median")),
                      ("Baseline: last 90 days", LastPeriodRule())]:
        res = cross_validate(est, X, y, cv=_cv(), scoring=SCORING)
        est.fit(X, y)
        rows.append(_row(name, "baseline", res, None, est, X, y))
        fitted[name] = est

    for name, est, _, grid in candidates(X):
        t = time.time()
        search = RandomizedSearchCV(est, grid, n_iter=N_ITER, cv=_cv(), scoring=SCORING,
                                    refit="mae", random_state=RANDOM_STATE, n_jobs=-1)
        search.fit(X, y)
        params = {k.split("__")[-1]: (float(v) if isinstance(v, (float, np.floating)) else v)
                  for k, v in search.best_params_.items()}
        rows.append(_row(name, "model", search.cv_results_, search.best_index_,
                         search.best_estimator_, X, y, params))
        fitted[name] = search.best_estimator_
        if verbose:
            print(f"[cv] {name:<38} CV MAE £{rows[-1]['cv_mae']:8.2f}  ({time.time() - t:4.1f}s)")

    table = pd.DataFrame(rows).set_index("model")
    return table, fitted


def select_model(table: pd.DataFrame) -> str:
    """Pick the tuned model with the lowest CV MAE (baselines are references, not candidates)."""
    return table[table["kind"] == "model"]["cv_mae"].idxmin()


def save_cv_results(table, fitted, chosen):
    CV_RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(CV_RESULTS_FILE)
    MODELS.mkdir(parents=True, exist_ok=True)
    joblib.dump({"name": chosen, "model": fitted[chosen],
                 "baselines": {k: v for k, v in fitted.items() if k.startswith("Baseline")}},
                SELECTED_FILE)
    rec = table.reset_index().round(4).to_dict(orient="records")
    update_metrics("cv_comparison", rec)
    update_metrics("selected_model", {"name": chosen, "rule": "lowest 5-fold CV MAE on the training set",
                                      "best_params": table.loc[chosen, "best_params"]})


# ---------------------------------------------------------------- final evaluation (test set)
def final_evaluation(verbose: bool = True):
    """Score the already-chosen model (and the baselines, for reference) on the test set once."""
    from retail.features import load_test_set, split_xy

    sel = joblib.load(SELECTED_FILE)
    X_train, y_train = load_train()
    X_test, y_test = split_xy(load_test_set("step 8: final evaluation of the selected model"))
    cv = pd.read_csv(CV_RESULTS_FILE, index_col="model")

    results = {}
    for name, est in [(sel["name"], sel["model"]), *sel["baselines"].items()]:
        results[name] = {
            "train": regression_metrics(y_train, est.predict(X_train)),
            "cv": {"mae": float(cv.loc[name, "cv_mae"]), "rmse": float(cv.loc[name, "cv_rmse"]),
                   "r2": float(cv.loc[name, "cv_r2"])},
            "test": regression_metrics(y_test, est.predict(X_test)),
        }
    pred = sel["model"].predict(X_test)
    extra = {
        "test_total_actual": float(y_test.sum()), "test_total_predicted": float(pred.sum()),
        "test_median_abs_error": float(np.median(np.abs(y_test - pred))),
        "test_mae_on_zero_target": float(np.abs(pred[y_test == 0]).mean()),
        "test_mae_on_positive_target": float(np.abs(y_test[y_test > 0] - pred[y_test > 0]).mean()),
        "n_test": int(len(y_test)), "n_test_zero": int((y_test == 0).sum()),
        "test_median_residual": float(np.median(y_test - pred)),
        "test_mean_residual": float(np.mean(y_test - pred)),
        "test_share_under_predicted": float((y_test > pred).mean()),
    }
    # Composition check: is the test sample harder? (explains test vs CV gap; no decision made)
    big = (y_test >= 10_000).to_numpy()
    err = np.abs(y_test.to_numpy() - pred)
    base_err = np.abs(y_test.to_numpy() - X_test["spend_last_90d"].to_numpy())
    extra.update({
        "test_target_mean": float(y_test.mean()), "test_target_median": float(y_test.median()),
        "test_share_zero": float((y_test == 0).mean()), "test_target_max": float(y_test.max()),
        "test_prediction_max": float(pred.max()), "test_prediction_min": float(pred.min()),
        "test_n_target_ge_10k": int(big.sum()),
        "test_ge_10k_per_1000": float(1000 * big.mean()),
        "train_ge_10k_per_1000": float(1000 * (y_train >= 10_000).mean()),
        "test_share_of_model_error_from_ge_10k": float(err[big].sum() / err.sum()),
        "test_mae_without_ge_10k_model": float(err[~big].mean()),
        "test_mae_without_ge_10k_baseline_last_90d": float(base_err[~big].mean()),
    })
    update_metrics("final", {"selected_model": sel["name"], "scores": results, "test_details": extra})
    if verbose:
        r = results[sel["name"]]
        print(f"[test] {sel['name']}: MAE £{r['test']['mae']:.2f} | RMSE £{r['test']['rmse']:.2f} "
              f"| R² {r['test']['r2']:.3f}")
    return results, extra, (X_test, y_test, pred)


def feature_importance(X_test, y_test, model, n_repeats: int = 20):
    """Permutation importance on the test set (MAE increase when a column is shuffled)."""
    res = permutation_importance(model, X_test, y_test, scoring="neg_mean_absolute_error",
                                 n_repeats=n_repeats, random_state=RANDOM_STATE, n_jobs=-1)
    imp = (pd.DataFrame({"feature": X_test.columns, "mae_increase": res.importances_mean,
                         "std": res.importances_std})
           .sort_values("mae_increase", ascending=False).reset_index(drop=True))
    update_metrics("permutation_importance", imp.round(4).to_dict(orient="records"))
    return imp


# ---------------------------------------------------------------- stretch: out-of-time check
def backtest_earlier_cutoff(verbose: bool = True) -> dict:
    """Does the model hold up over time?

    Train the selected model configuration (same hyperparameters, fresh fit) at an EARLIER
    cutoff (main cutoff - 90 days): features before 2011-06-13, target = spend in the 90 days
    after. Its target window ends exactly at the main cutoff, so nothing it learns comes from
    after the main cutoff. Then predict the main-cutoff TRAINING customers (target window
    Sep-Dec 2011). The test set is not used.
    """
    from sklearn.base import clone

    from retail.features import build_customer_table, split_xy

    tx = pd.read_parquet(CLEAN_FILE)
    main_cutoff = compute_cutoff(tx["InvoiceDate"])
    early_cutoff = main_cutoff - pd.Timedelta(days=HORIZON_DAYS)
    early = build_customer_table(tx[tx["InvoiceDate"] < main_cutoff], early_cutoff)
    X_early, y_early = split_xy(early)

    sel = joblib.load(SELECTED_FILE)
    model = clone(sel["model"]).fit(X_early, y_early)

    X_now, y_now = load_train()  # main-cutoff training customers (future window Sep-Dec)
    res = {
        "early_cutoff": str(early_cutoff.date()), "main_cutoff": str(main_cutoff.date()),
        "early_customers": int(len(early)), "early_share_zero": float((y_early == 0).mean()),
        "early_target_mean": float(y_early.mean()),
        "evaluated_on": "main-cutoff training customers (test set untouched)",
        "n_evaluated": int(len(y_now)),
        "model_trained_early": regression_metrics(y_now, model.predict(X_now)),
        "baseline_last_90_days": regression_metrics(y_now, LastPeriodRule().predict(X_now)),
        "in_time_cv": {k: float(pd.read_csv(CV_RESULTS_FILE, index_col="model").loc[sel["name"], f"cv_{k}"])
                       for k in ("mae", "rmse", "r2")},
        "total_actual": float(y_now.sum()),
        "total_predicted_early_model": float(model.predict(X_now).sum()),
    }
    update_metrics("backtest", res)
    if verbose:
        print(f"[backtest] trained at {res['early_cutoff']} ({len(early):,} customers) -> "
              f"MAE £{res['model_trained_early']['mae']:.2f} on Sep-Dec vs naive "
              f"£{res['baseline_last_90_days']['mae']:.2f}")
    return res


# ---------------------------------------------------------------- saving
def save_model(model, name: str):
    from retail.features import CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES

    MODELS.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_FILE)
    m = read_metrics()
    meta = {
        "model_name": name,
        "model_file": MODEL_FILE.name,
        "trained_on": "training customers only (80%)",
        "cutoff": m["data"]["cutoff"], "horizon_days": m["data"]["horizon_days"],
        "target": f"{TARGET}: net spend (£) in the {HORIZON_DAYS} days after the cutoff",
        "features": FEATURES, "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "best_params": m["selected_model"]["best_params"],
        "metrics": m["final"]["scores"][name],
        "versions": {"python": __import__("platform").python_version(),
                     "scikit-learn": sklearn.__version__, "pandas": pd.__version__,
                     "numpy": np.__version__, "joblib": joblib.__version__},
        "random_state": RANDOM_STATE,
    }
    METADATA_FILE.write_text(json.dumps(meta, indent=2))
    return meta


def main():
    import matplotlib
    matplotlib.use("Agg")  # no windows when run from the command line
    from retail.evaluate import (plot_pred_vs_actual, plot_residual_hist, plot_residuals_vs_pred,
                                 plot_score_bars)

    t0 = time.time()
    prepare_data()
    train_diagnostics()
    X, y = load_train()
    table, fitted = run_cv_comparison(X, y)
    chosen = select_model(table)
    save_cv_results(table, fitted, chosen)
    print(f"[select] {chosen} (lowest CV MAE)")

    results, extra, (X_test, y_test, pred) = final_evaluation()
    plot_pred_vs_actual(y_test, pred, f"Test set: predicted vs actual ({chosen})", "08_pred_vs_actual.png")
    plot_residuals_vs_pred(y_test, pred, f"Test set: residuals vs predicted ({chosen})", "08_residuals_vs_pred.png")
    plot_residual_hist(y_test, pred, f"Test set: residual distribution ({chosen})", "08_residual_hist.png")
    bars = pd.DataFrame({n: {s: r[s]["mae"] for s in ("train", "cv", "test")} for n, r in results.items()}).T
    plot_score_bars(bars, "mae", "MAE on train, CV and test (lower is better)", "08_scores_train_cv_test.png",
                    "Mean absolute error (£)")

    sel = joblib.load(SELECTED_FILE)
    imp = feature_importance(X_test, y_test, sel["model"])
    print("[importance] top 3:", ", ".join(imp["feature"].head(3)))
    save_model(sel["model"], chosen)
    backtest_earlier_cutoff()
    print(f"[save] {MODEL_FILE.relative_to(MODEL_FILE.parents[1])} + metadata.json "
          f"({time.time() - t0:.0f}s total)")


if __name__ == "__main__":
    main()

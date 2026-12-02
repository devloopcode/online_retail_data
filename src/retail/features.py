"""Build one row per customer: features from BEFORE the cutoff, target from AFTER it.

Time leakage guard: every feature is computed from `past`, which is
`tx[tx.InvoiceDate < cutoff]`. The target uses only [cutoff, cutoff + horizon).
Nothing on or after the cutoff can reach a feature. tests/test_features.py checks this.
"""
from __future__ import annotations

import inspect
from datetime import datetime

import pandas as pd
from sklearn.model_selection import train_test_split

from retail.config import (HORIZON_DAYS, ID_COL, RANDOM_STATE, TARGET, TEST_ACCESS_LOG,
                           TEST_FILE, TEST_SIZE)

NUMERIC_FEATURES = [
    "recency_days",               # days from last purchase to cutoff
    "tenure_days",                # days from first purchase to cutoff
    "frequency",                  # number of purchase invoices
    "monetary_total",             # total purchase value (£), before returns
    "monetary_avg_invoice",       # average purchase value per invoice (£)
    "n_products",                 # distinct stock codes bought
    "avg_basket_items",           # average units per invoice
    "avg_days_between_invoices",  # NaN if the customer has only one invoice
    "return_rate",                # returned value / purchased value
    "spend_last_30d",             # net spend in the 30 days before cutoff (£, >= 0)
    "spend_last_90d",             # net spend in the 90 days before cutoff (£, >= 0)
]
CATEGORICAL_FEATURES = ["country"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def _net_spend(tx: pd.DataFrame, start, end) -> pd.Series:
    """Net spend (purchases minus returns) per customer in [start, end), clipped at 0."""
    window = tx[(tx["InvoiceDate"] >= start) & (tx["InvoiceDate"] < end)]
    return window.groupby(ID_COL)["LineTotal"].sum().clip(lower=0)


def build_customer_table(tx: pd.DataFrame, cutoff: pd.Timestamp,
                         horizon_days: int = HORIZON_DAYS) -> pd.DataFrame:
    """Return one row per customer with >= 1 purchase before `cutoff`."""
    cutoff = pd.Timestamp(cutoff)
    day = pd.Timedelta(days=1)

    past = tx[tx["InvoiceDate"] < cutoff]          # <- the ONLY input to features
    buys = past[~past["is_return"]]
    rets = past[past["is_return"]]
    g = buys.groupby(ID_COL)

    feat = pd.DataFrame(index=pd.Index(sorted(buys[ID_COL].unique()), name=ID_COL))
    feat["recency_days"] = (cutoff - g["InvoiceDate"].max()) / day
    feat["tenure_days"] = (cutoff - g["InvoiceDate"].min()) / day
    feat["frequency"] = g["InvoiceNo"].nunique()
    feat["monetary_total"] = g["LineTotal"].sum()
    feat["monetary_avg_invoice"] = feat["monetary_total"] / feat["frequency"]
    feat["n_products"] = g["StockCode"].nunique()

    per_invoice = buys.groupby([ID_COL, "InvoiceNo"]).agg(
        items=("Quantity", "sum"), date=("InvoiceDate", "min"))
    feat["avg_basket_items"] = per_invoice.groupby(ID_COL)["items"].mean()
    span = per_invoice.groupby(ID_COL)["date"].agg(lambda d: (d.max() - d.min()) / day)
    gaps = feat["frequency"] - 1
    feat["avg_days_between_invoices"] = (span / gaps).where(gaps > 0)  # NaN for one-time buyers

    returned = (-rets.groupby(ID_COL)["LineTotal"].sum()).reindex(feat.index, fill_value=0.0)
    feat["return_rate"] = returned / feat["monetary_total"]

    for days in (30, 90):
        feat[f"spend_last_{days}d"] = (_net_spend(past, cutoff - pd.Timedelta(days=days), cutoff)
                                       .reindex(feat.index, fill_value=0.0))

    # Country: the customer's most common country before the cutoff (ties -> alphabetical).
    feat["country"] = (past.groupby(ID_COL)["Country"]
                           .agg(lambda s: s.value_counts().sort_index().idxmax())
                           .reindex(feat.index).astype(str))

    # Target: net spend in [cutoff, cutoff + horizon). Customers with no purchase -> 0.
    end = cutoff + pd.Timedelta(days=horizon_days)
    feat[TARGET] = _net_spend(tx, cutoff, end).reindex(feat.index, fill_value=0.0)

    return feat.reset_index()[[ID_COL] + FEATURES + [TARGET]]


def raw_future_net(tx: pd.DataFrame, cutoff, horizon_days: int = HORIZON_DAYS) -> pd.Series:
    """Unclipped future net spend, only to report how many targets were clipped at 0."""
    end = pd.Timestamp(cutoff) + pd.Timedelta(days=horizon_days)
    w = tx[(tx["InvoiceDate"] >= cutoff) & (tx["InvoiceDate"] < end)]
    return w.groupby(ID_COL)["LineTotal"].sum()


def split_customers(table: pd.DataFrame, test_size=TEST_SIZE, random_state=RANDOM_STATE):
    """80/20 split by customer. Each customer is one row, so no customer is in both sets.

    Stratified on "did they buy in the next 90 days?" so both sets get the same share of zeros.
    """
    strata = (table[TARGET] > 0).astype(int)
    train, test = train_test_split(table, test_size=test_size, random_state=random_state,
                                   stratify=strata)
    assert set(train[ID_COL]).isdisjoint(test[ID_COL])
    return train.reset_index(drop=True), test.reset_index(drop=True)


def split_xy(df: pd.DataFrame):
    """Features X (no ID, no target) and target y."""
    X = df[FEATURES].copy()
    y = df[TARGET].copy()
    assert TARGET not in X.columns and ID_COL not in X.columns
    return X, y


def load_test_set(purpose: str) -> pd.DataFrame:
    """The ONLY way to read the test set. Each read is appended to reports/test_set_access.log."""
    caller = inspect.stack()[1]
    TEST_ACCESS_LOG.parent.mkdir(parents=True, exist_ok=True)
    with TEST_ACCESS_LOG.open("a", encoding="utf-8") as f:
        f.write(f"{datetime.now().isoformat(timespec='seconds')}\t{purpose}\t"
                f"{caller.filename.split('/')[-1]}:{caller.function}\n")
    return pd.read_parquet(TEST_FILE)

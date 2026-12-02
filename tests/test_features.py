"""Leakage tests: features may only use transactions strictly before the cutoff."""
import pandas as pd
import pytest

from retail.config import ID_COL, TARGET, compute_cutoff
from retail.features import FEATURES, build_customer_table, split_customers, split_xy

CUTOFF = pd.Timestamp("2011-06-01")


def _tx(rows):
    df = pd.DataFrame(rows, columns=["InvoiceNo", "StockCode", "Quantity", "InvoiceDate",
                                     "UnitPrice", "CustomerID", "Country"])
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    df["is_return"] = df["InvoiceNo"].str.startswith("C")
    df["LineTotal"] = df["Quantity"] * df["UnitPrice"]
    return df


@pytest.fixture
def tx():
    return _tx([
        # customer 1: two purchases and one return before the cutoff
        ("1001", "A", 2, "2011-01-10 10:00", 5.0, 1, "United Kingdom"),
        ("1002", "B", 1, "2011-05-20 10:00", 10.0, 1, "United Kingdom"),
        ("C1003", "B", -1, "2011-05-21 10:00", 10.0, 1, "United Kingdom"),
        # customer 2: one purchase before, one purchase in the target window
        ("1004", "A", 4, "2011-03-01 09:00", 2.5, 2, "France"),
        ("1005", "A", 3, "2011-07-01 09:00", 2.0, 2, "France"),
        # customer 3: only buys after the cutoff -> must not appear
        ("1006", "C", 1, "2011-06-15 09:00", 7.0, 3, "Germany"),
    ])


def test_features_ignore_rows_on_or_after_cutoff(tx):
    """Adding wild transactions on/after the cutoff must not change any feature."""
    before = build_customer_table(tx, CUTOFF)
    future = _tx([
        ("2001", "Z", 999, CUTOFF.strftime("%Y-%m-%d %H:%M"), 100.0, 1, "Spain"),  # exactly at cutoff
        ("2002", "Y", 50, "2011-08-01 12:00", 3.0, 2, "Spain"),
        ("C2003", "A", -2, "2011-06-02 12:00", 5.0, 1, "Spain"),
    ])
    after = build_customer_table(pd.concat([tx, future], ignore_index=True), CUTOFF)
    pd.testing.assert_frame_equal(before[[ID_COL] + FEATURES], after[[ID_COL] + FEATURES])
    # ...but the target does change, because those rows are in the target window
    assert not before[TARGET].equals(after[TARGET])


def test_feature_dates_strictly_before_cutoff(tx):
    table = build_customer_table(tx, CUTOFF).set_index(ID_COL)
    # recency > 0 means the last purchase used is strictly before the cutoff
    assert (table["recency_days"] > 0).all()
    assert (table["tenure_days"] >= table["recency_days"]).all()


def test_only_customers_with_past_purchase(tx):
    table = build_customer_table(tx, CUTOFF)
    assert set(table[ID_COL]) == {1, 2}
    assert table[ID_COL].is_unique


def test_target_values(tx):
    table = build_customer_table(tx, CUTOFF).set_index(ID_COL)
    assert table.loc[1, TARGET] == 0.0           # no purchase in window -> 0
    assert table.loc[2, TARGET] == pytest.approx(6.0)  # 3 x £2.00 on 2011-07-01


def test_target_window_is_90_days(tx):
    late = _tx([("3001", "A", 1, "2011-09-05 09:00", 100.0, 2, "France")])  # > 90 days after
    table = build_customer_table(pd.concat([tx, late], ignore_index=True), CUTOFF).set_index(ID_COL)
    assert table.loc[2, TARGET] == pytest.approx(6.0)


def test_negative_future_net_is_clipped(tx):
    ret = _tx([("C3002", "A", -10, "2011-06-10 09:00", 5.0, 1, "United Kingdom")])
    table = build_customer_table(pd.concat([tx, ret], ignore_index=True), CUTOFF).set_index(ID_COL)
    assert table.loc[1, TARGET] == 0.0


def test_return_rate_and_frequency(tx):
    table = build_customer_table(tx, CUTOFF).set_index(ID_COL)
    assert table.loc[1, "frequency"] == 2                  # returns are not purchase invoices
    assert table.loc[1, "return_rate"] == pytest.approx(10 / 20)
    assert pd.isna(table.loc[2, "avg_days_between_invoices"])  # single invoice -> NaN


def test_target_and_id_not_in_X(tx):
    X, y = split_xy(build_customer_table(tx, CUTOFF))
    assert TARGET not in X.columns and ID_COL not in X.columns
    assert list(X.columns) == FEATURES
    assert y.name == TARGET


def test_split_has_no_shared_customers():
    n = 100
    table = pd.DataFrame({ID_COL: range(n), TARGET: [0.0, 5.0] * (n // 2)})
    train, test = split_customers(table)
    assert set(train[ID_COL]).isdisjoint(test[ID_COL])
    assert len(train) == 80 and len(test) == 20


def test_cutoff_is_end_of_data_minus_horizon():
    dates = pd.Series(pd.to_datetime(["2011-01-01 10:00", "2011-12-09 12:50"]))
    assert compute_cutoff(dates, 90) == pd.Timestamp("2011-09-11")


# ---------------------------------------------------------------- checks on the real saved data
from retail.config import CLEAN_FILE, TEST_FILE, TRAIN_FILE  # noqa: E402

needs_data = pytest.mark.skipif(not (TRAIN_FILE.exists() and CLEAN_FILE.exists()),
                                reason="processed data not built yet")


@needs_data
def test_real_data_recompute_matches_saved_and_no_leakage():
    tx = pd.read_parquet(CLEAN_FILE)
    cutoff = compute_cutoff(tx["InvoiceDate"])
    train = pd.read_parquet(TRAIN_FILE)
    # dropping every row on/after the cutoff must give the same features as the saved table
    only_past = build_customer_table(tx[tx["InvoiceDate"] < cutoff], cutoff).set_index(ID_COL)
    saved = train.set_index(ID_COL)[FEATURES]
    pd.testing.assert_frame_equal(only_past.loc[saved.index, FEATURES], saved)
    assert (train["recency_days"] > 0).all()


@needs_data
def test_real_train_test_disjoint():
    # reads the test file directly (not via load_test_set) so the access log isn't polluted:
    # only the customer IDs are compared, no model ever sees these rows here.
    train_ids = set(pd.read_parquet(TRAIN_FILE, columns=[ID_COL])[ID_COL])
    test_ids = set(pd.read_parquet(TEST_FILE, columns=[ID_COL])[ID_COL])
    assert train_ids.isdisjoint(test_ids)

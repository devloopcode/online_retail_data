"""Tests for the cleaning functions in retail.clean."""
import pandas as pd

from retail.clean import (clean_transactions, drop_exact_duplicates, drop_extreme_cancelled_pairs,
                          drop_missing_customer, drop_non_product_codes, drop_nonpositive_price,
                          flag_returns)


def _raw(rows):
    df = pd.DataFrame(rows, columns=["InvoiceNo", "StockCode", "Description", "Quantity",
                                     "InvoiceDate", "UnitPrice", "CustomerID", "Country"])
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    df["CustomerID"] = df["CustomerID"].astype("Int64")
    for c in ("InvoiceNo", "StockCode", "Description", "Country"):
        df[c] = df[c].astype("string")
    return df


RAW = _raw([
    ("1", "85123A", "HEART", 6, "2011-01-01 10:00", 2.55, 1, "United Kingdom"),
    ("1", "85123A", "HEART", 6, "2011-01-01 10:00", 2.55, 1, "United Kingdom"),     # exact dup
    ("2", "22423", "CAKESTAND", 1, "2011-01-02 10:00", 12.75, None, "United Kingdom"),  # no id
    ("3", "22423", "CAKESTAND", 1, "2011-01-03 10:00", 0.0, 2, "France"),          # price 0
    ("4", "POST", "POSTAGE", 1, "2011-01-04 10:00", 18.0, 2, "France"),            # fee
    ("5", "23166", "JAR", 74215, "2011-01-05 10:00", 1.04, 3, "United Kingdom"),   # typo...
    ("C6", "23166", "JAR", -74215, "2011-01-05 10:15", 1.04, 3, "United Kingdom"), # ...cancelled
    ("7", "23166", "JAR", 12, "2011-01-06 10:00", 1.04, 3, "United Kingdom"),
    ("C8", "23166", "JAR", -2, "2011-01-07 10:00", 1.04, 3, "United Kingdom"),     # normal return
])


def test_each_function_returns_df_and_log_with_counts():
    for fn in (drop_missing_customer, drop_nonpositive_price, drop_non_product_codes,
               drop_extreme_cancelled_pairs, drop_exact_duplicates):
        out, entry = fn(RAW)
        assert isinstance(out, pd.DataFrame)
        assert entry["rows_before"] == len(RAW)
        assert entry["rows_after"] == len(out)
        assert entry["rows_removed"] == len(RAW) - len(out)
        assert entry["reason"]


def test_drop_missing_customer():
    out, _ = drop_missing_customer(RAW)
    assert out["CustomerID"].notna().all() and len(out) == len(RAW) - 1


def test_drop_nonpositive_price():
    out, _ = drop_nonpositive_price(RAW)
    assert (out["UnitPrice"] > 0).all() and len(out) == len(RAW) - 1


def test_drop_non_product_codes_keeps_products():
    out, _ = drop_non_product_codes(RAW)
    assert "POST" not in set(out["StockCode"])
    assert "85123A" in set(out["StockCode"])


def test_extreme_pair_removed_but_normal_return_kept():
    out, entry = drop_extreme_cancelled_pairs(RAW)
    assert entry["rows_removed"] == 2
    assert out["Quantity"].abs().max() < 10_000
    assert "C8" in set(out["InvoiceNo"])  # small return stays


def test_unmatched_extreme_line_is_kept():
    lone = _raw([("9", "11111", "X", 20000, "2011-01-01", 0.1, 5, "United Kingdom")])
    out, entry = drop_extreme_cancelled_pairs(lone)
    assert entry["rows_removed"] == 0 and len(out) == 1


def test_flag_returns_and_line_total():
    out, _ = flag_returns(RAW)
    assert out.loc[out["InvoiceNo"] == "C8", "is_return"].item()
    assert not out.loc[out["InvoiceNo"] == "7", "is_return"].item()
    assert out.loc[out["InvoiceNo"] == "7", "LineTotal"].item() == 12 * 1.04


def test_drop_exact_duplicates():
    out, entry = drop_exact_duplicates(RAW)
    assert entry["rows_removed"] == 1 and not out.duplicated().any()


def test_full_cleaning_result():
    out, log = clean_transactions(RAW)
    # kept: invoice 1 (once), 7 and C8
    assert sorted(out["InvoiceNo"]) == ["1", "7", "C8"]
    assert ((out["Quantity"] < 0) == out["is_return"]).all()
    assert out.isna().sum().sum() == 0
    assert [e["rows_after"] for e in log][-1] == len(out)

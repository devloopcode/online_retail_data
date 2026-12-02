"""Load the raw UCI Online Retail data.

The first call downloads the data with `ucimlrepo` and saves an untouched copy
in data/raw/. Later calls read that copy, so we don't download every time.
"""
import pandas as pd

from retail.config import RAW_FILE, UCI_DATASET_ID, ensure_dirs

RAW_COLUMNS = [
    "InvoiceNo", "StockCode", "Description", "Quantity",
    "InvoiceDate", "UnitPrice", "CustomerID", "Country",
]


def download_raw() -> pd.DataFrame:
    """Fetch dataset 352 from the UCI repository and cache it as CSV."""
    from ucimlrepo import fetch_ucirepo  # imported here so other code doesn't need the network

    try:
        df = fetch_ucirepo(id=UCI_DATASET_ID).data.original
    except Exception as err:  # noqa: BLE001 - we want a clear message for any failure
        raise RuntimeError(
            "Could not download the dataset with ucimlrepo. Please download "
            "'Online Retail.xlsx' from https://archive.ics.uci.edu/dataset/352 "
            "and put it in data/raw/."
        ) from err
    ensure_dirs()
    df.to_csv(RAW_FILE, index=False)
    return df


def load_raw() -> pd.DataFrame:
    """Return the raw transactions with sensible types (nothing is removed)."""
    if not RAW_FILE.exists():
        download_raw()
    df = pd.read_csv(
        RAW_FILE,
        dtype={"InvoiceNo": "string", "StockCode": "string", "Description": "string",
               "Country": "string"},
    )
    assert list(df.columns) == RAW_COLUMNS, f"Unexpected columns: {list(df.columns)}"
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], format="%m/%d/%Y %H:%M")
    df["CustomerID"] = df["CustomerID"].astype("Int64")  # whole numbers that may be missing
    return df

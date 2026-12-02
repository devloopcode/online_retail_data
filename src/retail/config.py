"""Project settings: paths, random seed, prediction horizon and cutoff logic.

Everything that more than one file needs lives here, so it is defined once.
"""
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
DATA_INTERIM = ROOT / "data" / "interim"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
FIGURES = ROOT / "figures"
REPORTS = ROOT / "reports"

RAW_FILE = DATA_RAW / "online_retail_ucimlrepo.csv"  # cached ucimlrepo download
CLEAN_FILE = DATA_INTERIM / "transactions_clean.parquet"
CUSTOMERS_ALL_FILE = DATA_PROCESSED / "customers_all.parquet"
TRAIN_FILE = DATA_PROCESSED / "customers_train.parquet"
TEST_FILE = DATA_PROCESSED / "customers_test.parquet"
MODEL_FILE = MODELS / "spend_model.joblib"
METADATA_FILE = MODELS / "metadata.json"
METRICS_FILE = REPORTS / "metrics.json"
DECISION_LOG_FILE = REPORTS / "decision_log.md"
TEST_ACCESS_LOG = REPORTS / "test_set_access.log"

# ---------------------------------------------------------------- modelling constants
UCI_DATASET_ID = 352
RANDOM_STATE = 42
HORIZON_DAYS = 90  # we predict spend in the next 90 days
TEST_SIZE = 0.20
CV_FOLDS = 5
FIG_DPI = 150

TARGET = "target_spend_90d"
ID_COL = "CustomerID"


def compute_cutoff(dates: pd.Series, horizon_days: int = HORIZON_DAYS) -> pd.Timestamp:
    """Cutoff = end of the data minus `horizon_days`.

    The "end of the data" is midnight after the last transaction day, so the
    90-day target window [cutoff, cutoff + 90 days) contains the last day in full.
    Only the dates are used: we never look at targets to choose the cutoff.
    """
    end = pd.Timestamp(dates.max()).normalize() + pd.Timedelta(days=1)
    return end - pd.Timedelta(days=horizon_days)


def ensure_dirs() -> None:
    for d in (DATA_RAW, DATA_INTERIM, DATA_PROCESSED, MODELS, FIGURES, REPORTS):
        d.mkdir(parents=True, exist_ok=True)

"""Cleaning functions.

Every function takes a DataFrame and returns (new_df, log_entry). The log entry
records what we did, how many rows there were before and after, why, and what
we could have done instead. The entries are written to reports/decision_log.md.
Nothing here fills in missing values: that happens later, inside the model pipeline.
"""
from __future__ import annotations

import re

import pandas as pd

from retail.config import DECISION_LOG_FILE

# Stock codes that are not products. Found by listing every code that doesn't
# look like a product code (5 digits + optional letters) in notebook 02.
NON_PRODUCT_CODES = ("POST", "DOT", "C2", "M", "D", "CRUK", "BANK CHARGES")
PRODUCT_CODE_PATTERN = r"^\d{5}[A-Za-z]{0,2}$"
EXTREME_QTY_THRESHOLD = 10_000


def _entry(step, action, before, after, reason, alternative=""):
    return {
        "step": step,
        "action": action,
        "rows_before": int(before),
        "rows_after": int(after),
        "rows_removed": int(before - after),
        "reason": reason,
        "alternative": alternative,
    }


def is_cancellation(df: pd.DataFrame) -> pd.Series:
    """True for lines on a cancelled invoice (InvoiceNo starts with 'C')."""
    return df["InvoiceNo"].str.startswith("C").fillna(False).astype(bool)


def drop_missing_customer(df):
    out = df[df["CustomerID"].notna()].copy()
    return out, _entry(
        "2", "Drop rows with missing CustomerID", len(df), len(out),
        "We predict spend per customer. A row without a customer can't be assigned to anyone, "
        "so it can't feed a feature or a target.",
        "Treat all missing-ID rows as one 'guest' customer. Rejected: it would mix thousands of "
        "unknown shoppers into one fake customer.",
    )


def drop_nonpositive_price(df):
    out = df[df["UnitPrice"] > 0].copy()
    return out, _entry(
        "2", "Drop rows with UnitPrice <= 0", len(df), len(out),
        "A sale at price 0 adds no spend and is usually a free sample, a correction or a "
        "data-entry line. Negative prices are accounting adjustments, not sales.",
        "Keep them. They'd add £0 to spend but inflate counts such as 'number of products'.",
    )


def drop_non_product_codes(df, codes=NON_PRODUCT_CODES):
    mask = df["StockCode"].isin(codes)
    out = df[~mask].copy()
    return out, _entry(
        "2", f"Drop non-product stock codes {list(codes)}", len(df), len(out),
        "Postage, carriage, manual adjustments, discounts, commission and bank charges aren't "
        "product purchases. Keeping them would mix fees into 'spend' and add fake 'products'.",
        "Keep postage as part of spend (it's money the customer paid). Logged as a possible "
        "variant. We chose product spend only, to keep the target's meaning clean.",
    )


def drop_extreme_cancelled_pairs(df, threshold=EXTREME_QTY_THRESHOLD):
    """Drop huge orders that the same customer cancelled in full (likely typos).

    A purchase line with Quantity >= threshold is dropped together with its
    cancellation line when there is a later 'C' invoice for the same customer and
    stock code with exactly the negative quantity. Extreme lines without a
    matching partner are kept and only reported.
    """
    cancel = is_cancellation(df)
    big_buy = df[(df["Quantity"] >= threshold) & ~cancel]
    big_cancel = df[(df["Quantity"] <= -threshold) & cancel]
    drop_idx = []
    for idx, row in big_buy.iterrows():
        match = big_cancel[
            (big_cancel["CustomerID"] == row["CustomerID"])
            & (big_cancel["StockCode"] == row["StockCode"])
            & (big_cancel["Quantity"] == -row["Quantity"])
            & (big_cancel["InvoiceDate"] >= row["InvoiceDate"])
        ]
        if len(match):
            drop_idx += [idx, match.index[0]]
    out = df.drop(index=drop_idx).copy()
    return out, _entry(
        "2", f"Drop purchase+cancellation pairs with abs(Quantity) >= {threshold:,}", len(df), len(out),
        "Each huge order was cancelled by the same customer minutes later: a data-entry error, "
        "not real demand. Net spend is £0 either way, but the gross purchase would blow up "
        "features like total spend and basket size.",
        "Cap (winsorize) quantities at a high percentile. Rejected: capping only one line of "
        "the pair would create fake net spend.",
    )


def flag_returns(df):
    """Keep cancellations, but mark them, and add the line total (Quantity x UnitPrice)."""
    out = df.copy()
    out["is_return"] = is_cancellation(out)
    # After cleaning, every negative quantity must be a cancellation and vice versa.
    assert ((out["Quantity"] < 0) == out["is_return"]).all(), "negative qty != cancellation"
    out["LineTotal"] = out["Quantity"] * out["UnitPrice"]
    return out, _entry(
        "2", "Keep cancellations, flag them as is_return, add LineTotal", len(df), len(out),
        "Returns are real behaviour. We keep them for a 'return rate' feature and so 'net spend' "
        "(purchases minus returns) can be computed. Purchase features use non-return rows only.",
        "Drop all cancellations. Rejected: we'd lose the return-rate signal and overstate spend.",
    )


def drop_exact_duplicates(df):
    out = df.drop_duplicates().copy()
    return out, _entry(
        "3", "Drop exact duplicate rows (all columns identical)", len(df), len(out),
        "Identical lines (same invoice, product, quantity, price, minute) are almost certainly "
        "logged twice. Keeping them double-counts spend and frequency.",
        "Keep them as genuine repeated scans. Rejected: the same invoice would never list the "
        "same product at the same price on two separate identical lines on purpose.",
    )


def clean_transactions(raw: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """Run all cleaning steps (2 and 3) in order and return the clean data + log."""
    log = []
    df = raw
    for fn in (drop_missing_customer, drop_nonpositive_price, drop_non_product_codes,
               drop_extreme_cancelled_pairs, flag_returns, drop_exact_duplicates):
        df, entry = fn(df)
        log.append(entry)
    return df.reset_index(drop=True), log


# ---------------------------------------------------------------- decision log
def _section_markers(name):
    return f"<!-- BEGIN {name} -->", f"<!-- END {name} -->"


def update_decision_log(section: str, entries: list[dict], intro: str = "", path=DECISION_LOG_FILE):
    """Write (or replace) one section of reports/decision_log.md.

    Each notebook owns one section, so re-running a notebook updates its part only.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    begin, end = _section_markers(section)
    lines = [begin, f"## {section}", ""]
    if intro:
        lines += [intro, ""]
    if entries and "rows_before" in entries[0]:
        lines += ["| # | Action | Rows before | Rows after | Removed |",
                  "|---|---|---:|---:|---:|"]
        for i, e in enumerate(entries, 1):
            lines.append(f"| {i} | {e['action']} | {e['rows_before']:,} | {e['rows_after']:,} "
                         f"| {e['rows_removed']:,} |")
        lines.append("")
    for i, e in enumerate(entries, 1):
        lines.append(f"**{i}. {e['action']}**  ")
        lines.append(f"- Why: {e['reason']}")
        if e.get("alternative"):
            lines.append(f"- Alternative considered: {e['alternative']}")
        lines.append("")
    lines.append(end)
    block = "\n".join(lines)

    header = ("# Decision log\n\nEvery decision that changes the data, with row counts. "
              "Generated by code (`retail.clean.update_decision_log`). Don't edit by hand.\n")
    text = path.read_text(encoding="utf-8") if path.exists() else header
    pattern = re.compile(re.escape(begin) + r".*?" + re.escape(end), re.S)
    if pattern.search(text):
        text = pattern.sub(lambda _: block, text)
    else:
        text = text.rstrip("\n") + "\n\n" + block + "\n"
    path.write_text(text, encoding="utf-8")

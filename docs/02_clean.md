# Step 2 — Clean the transactions

Notebook: `notebooks/02_clean.ipynb` · Code: `src/retail/clean.py` · Log: `reports/decision_log.md`

## What
We looked at sample rows of each problem type, then decided what to do with each one. Every cleaning function returns the new data **and** a log entry with row counts before and after. We didn't fill any missing values here.

## Why
Each bad row becomes a wrong feature later.
- *Tiny example:* customer 16446 ordered **80,995** paper birds (£168,469.60) and cancelled 12 minutes later. If we keep the purchase line, their "total spend" looks enormous. If we only drop it, the cancellation line looks like a huge return.
- *Why log everything:* in an interview, "I removed some outliers" is weak. "I removed 4 rows: two typo orders and their cancellations, here is the evidence" is strong. The log makes the work reproducible and easy to check.
- *Why order matters:* we dropped missing-ID rows first. That removed all 1,336 negative-quantity rows that were *not* cancellations, since they all had no customer. If we'd checked negative quantities first, we would have designed a rule for a problem that disappears anyway.

## How
Every function looks like this (simplified):
```python
def drop_nonpositive_price(df):
    out = df[df["UnitPrice"] > 0].copy()        # keep only rows with a real price
    return out, _entry("2", "Drop rows with UnitPrice <= 0",
                       len(df), len(out),       # rows before and after
                       reason, alternative)     # why, and what else we could do
```
- `df[condition]` keeps rows where the condition is true. `.copy()` makes a new table, so the original is never changed by accident.
- `_entry(...)` builds a small dictionary: action, rows before/after/removed, reason and alternative.
- `update_decision_log(...)` writes those dictionaries as a table into `reports/decision_log.md`.

The decisions, in order:
1. **Missing `CustomerID` → drop.** We predict per customer. A row with no customer can't belong to anyone.
2. **`UnitPrice <= 0` → drop.** A £0 line is a free item or a correction. It adds no spend but would inflate counts like "number of products".
3. **Non-product codes → drop.** We listed every stock code that doesn't look like a product (5 digits + optional letters). We found postage (`POST`, `DOT`), carriage (`C2`), manual adjustments (`M`), discounts (`D`), charity commission (`CRUK`) and `BANK CHARGES`. We kept `PADS` because it's a real product (cushion pads).
4. **Extreme quantities → drop only the typo pairs.** Two orders of ≥10,000 units were each cancelled by the same customer within minutes. We dropped those 4 lines. Big orders between 3,000 and 9,360 units look like wholesale buying, so we kept them.
5. **Cancellations → keep and flag.** `is_return = InvoiceNo starts with "C"`. We assert that every negative quantity is a cancellation and vice versa. We also add `LineTotal = Quantity × UnitPrice`. Returns have a negative line total.

## Results (real output)
| # | Action | Rows before | Rows after | Removed |
|---|---|---:|---:|---:|
| 1 | Drop missing CustomerID | 541,909 | 406,829 | 135,080 |
| 2 | Drop UnitPrice <= 0 | 406,829 | 406,789 | 40 |
| 3 | Drop non-product codes | 406,789 | 404,879 | 1,910 |
| 4 | Drop extreme cancelled pairs (≥10,000 units) | 404,879 | 404,875 | 4 |
| 5 | Flag returns, add LineTotal | 404,875 | 404,875 | 0 |

- Kept 404,875 of 541,909 rows (74.7%).
- Return lines kept: 8,537 (2.11% of rows).
- Total purchase value £8,515,413.45; total returned value £228,750.13.
- After cleaning: 0 missing values in every column. The 1,454 missing descriptions were all in rows we dropped.
- Largest remaining |Quantity|: 9,360. That's a cancellation of a £0.03 item.

## What the results mean
- Almost all removed rows (135,080 of 137,034) are the missing-customer rows. The other rules are small surgical fixes.
- After cleaning, the data is consistent: negative quantity ⇔ cancellation, every price > 0, no missing values.
- Returns are about 2.7% of purchase value (£228,750 / £8,515,413). That's small but real, so a return-rate feature might carry signal.

## Interview line
"I cleaned in a deliberate order: first the rows that can't belong to a customer, then invalid prices, fee codes and two typo orders. I kept returns as a feature instead of deleting them, and logged every rule with before/after counts."

## Check yourself
1. Why did we keep cancellations instead of deleting them?
<details><summary>Answer</summary>They're real customer behaviour. We need them to compute net spend (purchases minus returns) for the target, and they give us a return-rate feature. Purchase-based features simply ignore them by filtering <code>is_return == False</code>.</details>

2. Why not just drop every line with Quantity > 10,000?
<details><summary>Answer</summary>Each huge order has a matching cancellation. Dropping only the purchase would leave a −£168k "return" and make the customer look like a massive returner. We drop the pair because together they are one typo.</details>

3. Why don't we fill missing values in this step?
<details><summary>Answer</summary>Filling uses statistics such as a median. If we compute them on all the data before splitting, information from the test set leaks into training. Filling belongs inside the model pipeline, which is fitted on the training set only (step 6).</details>

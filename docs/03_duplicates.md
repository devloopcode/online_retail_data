# Step 3 — Remove duplicates

Notebook: `notebooks/03_duplicates.ipynb` · Code: `retail.clean.drop_exact_duplicates`

## What
We found rows that are exact copies of an earlier row and dropped them. Then we checked again with the ID column `InvoiceNo` ignored, to find "near-duplicates" that differ only in their invoice number. We saved the clean transactions to `data/interim/transactions_clean.parquet`.

## Why
Duplicates double-count behaviour.
- *Tiny example:* invoice 536409 lists "UNION JACK FLAG LUGGAGE TAG, qty 1, £1.25" twice in the same minute. Without dedup, customer 17908's spend and "number of lines" for that tag are doubled.
- *Why before building the customer table:* once rows are summed into one row per customer, the copies are invisible. You can't find them anymore.
- *Why re-check without the ID:* IDs make rows look unique. Two rows that differ only in `InvoiceNo` could be the same order typed in twice. We have to look at them and decide, not ignore them.

## How
```python
df.duplicated().sum()                          # count rows that equal an earlier row
df.duplicated(keep=False)                      # mark ALL copies (to show both sides)
df = df.drop_duplicates()                      # keep the first copy of each group
cols_no_id = [c for c in df.columns if c != "InvoiceNo"]
df.duplicated(subset=cols_no_id).sum()         # duplicates once the ID is ignored
```
- `keep=False` marks every member of a duplicate group, so we can print both copies side by side.
- `subset=cols_no_id` compares rows on every column except `InvoiceNo`.
- A consistency check confirms that `clean_transactions()` (used by `train.py`) produces exactly the same table as notebooks 02 + 03 run step by step.

## Results (real output)
| Check | Rows |
|---|---:|
| Rows after step 2 | 404,875 |
| Exact duplicates (copies of an earlier row) | 5,220 |
| Rows after dropping them | 399,655 |
| Near-duplicates (same except `InvoiceNo`) | 39 (0 of them returns) |
| `clean_transactions()` matches notebooks | True |

Clean data: **399,655 rows, 4,361 customers, 21,781 invoices**, 2010-12-01 → 2011-12-09.

## What the results mean
- About 1.3% of the cleaned rows were exact copies. That's enough to distort a few customers' spend if we kept them.
- Only 39 rows are near-duplicates. They sit on two *different* invoices in the same minute (for example customer 13317, invoices 554560 and 554561). Two invoices are two business documents, so we **kept** them. The alternative (drop them) is in the decision log. Its impact would be at most 39 rows, about 0.01%.
- 4,361 customers remain. 11 of the 4,372 seen in step 1 disappeared because all their rows were removed (missing price, fees or a typo pair, for example customer 12346).

## Interview line
"I removed 5,220 exact duplicate lines before aggregating. Then I re-checked with the invoice ID ignored and found only 39 near-duplicates on separate invoices, which I kept and documented."

## Check yourself
1. Why must deduplication happen before we build one row per customer?
<details><summary>Answer</summary>After summing to customer level, the copies are hidden inside the totals. We can only see and remove a duplicate line while the data is still at line level.</details>

2. What does "dropping ID-like columns before re-checking" catch?
<details><summary>Answer</summary>Rows that are identical in every meaningful way but have a different ID, such as an order typed twice under two invoice numbers. A plain <code>duplicated()</code> misses them because the IDs differ.</details>

3. Why did we keep the 39 near-duplicates?
<details><summary>Answer</summary>They're on different invoices, so they could be real separate orders. We can't prove they are errors, the effect is tiny (39 of 399,655 rows), and we logged the alternative so it can be tested.</details>

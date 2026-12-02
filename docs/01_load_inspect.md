# Step 1 — Load and inspect

Notebook: `notebooks/01_load_inspect.ipynb` · Code: `src/retail/data.py`

## What
We downloaded the UCI Online Retail data with `ucimlrepo` and measured it: size, column types, missing values, duplicates, date range and counts. This step is measurement only. We drew no conclusions and removed nothing.

## Why
You can't clean data you haven't measured. If we skip this step we have to guess.
- *Tiny example:* if we assume "a few rows have no customer ID" and just drop them, we never notice that the "few" is **135,080 rows (24.93%)**, a quarter of the data. That's a big decision. It should be made on purpose and written down, not by accident.

## How
```python
df = load_raw()
```
- `load_raw()` (in `src/retail/data.py`) checks whether `data/raw/online_retail_ucimlrepo.csv` exists.
- If it doesn't exist, it calls `fetch_ucirepo(id=352)` and saves the result unchanged. Raw data is never edited.
- It reads the CSV and gives each column a sensible type:
  - `InvoiceNo` and `StockCode` are **strings**, not numbers. Some contain letters ("C536379", "85123A"). As numbers, they would break or lose those letters.
  - `InvoiceDate` is parsed into a real date-time (`format="%m/%d/%Y %H:%M"`). This lets us compare dates later.
  - `CustomerID` becomes `Int64`, a whole number type that can still hold "missing".
- An `assert` checks that the 8 columns are exactly the ones we expect. If the source changes, we fail loudly instead of continuing with wrong data.

```python
df.isna().sum()          # missing values per column
df.duplicated().sum()    # rows where every column equals an earlier row
df["CustomerID"].nunique()
```

## Results (real output)
| Measure | Value |
|---|---|
| Shape | 541,909 rows × 8 columns |
| Date range | 2010-12-01 08:26 → 2011-12-09 12:50 (373 days) |
| Distinct customers / invoices / countries / stock codes | 4,372 / 25,900 / 38 / 4,070 |
| Missing `CustomerID` | 135,080 rows (24.93%) |
| Missing `Description` | 1,454 rows (0.27%) |
| Exact duplicate rows | 5,268 (0.97%) |
| Invoices starting with "C" | 9,288 rows |
| `Quantity < 0` | 10,624 rows |
| `UnitPrice == 0` / `< 0` | 2,515 / 2 rows |
| Quantity min / max | −80,995 / 80,995 |
| UnitPrice min / max | −11,062.06 / 38,970.00 |
| Top country | United Kingdom, 495,478 rows |

## What the results mean
- The data is **one row per product line on an invoice**, not one row per customer. We'll have to aggregate it later.
- A quarter of the rows have no customer. We can't use them for a per-customer prediction.
- Some rows can't be normal sales: negative quantities, zero or negative prices, and a quantity of 80,995. Step 2 looks at each of these.
- There are more negative-quantity rows (10,624) than "C" invoices (9,288). So some negative quantities are *not* cancellations. Step 2 checks where they are.
- The data is very UK-heavy (495,478 of 541,909 rows).

## Interview line
"Before cleaning anything I measured the raw data: 541,909 invoice lines over 373 days, a quarter of them with no customer ID, plus negative quantities and zero prices that I investigated one by one."

## Check yourself
1. Why do we load `InvoiceNo` as text and not as a number?
<details><summary>Answer</summary>Some invoice numbers start with "C" (cancellations). As a number, "C536379" would fail to parse, or the "C" would be lost. The column is an identifier, not a quantity, so text is the right type.</details>

2. Why does `load_raw` save a copy of the download and never change it?
<details><summary>Answer</summary>So every later step starts from the same untouched source. If cleaning has a bug, we can always rerun it from the original. It's also faster than downloading every time.</details>

3. The data has 541,909 rows. Is that the number of customers?
<details><summary>Answer</summary>No. Each row is one product line on an invoice. There are only 4,372 distinct customer IDs. We'll aggregate rows to one row per customer in step 4.</details>

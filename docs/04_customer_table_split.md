# Step 4 — Build the customer table, then split

Notebook: `notebooks/04_customer_table_split.ipynb` · Code: `src/retail/features.py`, `retail.config.compute_cutoff` · Tests: `tests/test_features.py`

## What
We chose a **cutoff date** from the data's dates. For every customer who bought something before the cutoff, we computed behaviour features from the time **before** it. The target is their **net spend in the 90 days after** it. Then we split these customers 80/20 into train and test, and saved the test set without looking at it.

## Why
**Time leakage.** We want to use the model on a real "today": we know the past and want to predict the next 90 days.
- *Tiny example of what goes wrong:* if "total spend" were computed over the *whole* year, a customer who spends £1,000 in October would have £1,000 in both the feature and the target. The model learns "target ≈ part of total spend", scores brilliantly, and is useless in real life, where October hasn't happened yet.
- With a cutoff, everything the model sees is from before 2011-09-11, and everything it predicts is after. That's exactly the real situation.

**Same customer in both sets.** If customer 12347 had rows in train *and* test, the model could memorise them, and the test score would be too optimistic. Our table has **one row per customer**, so a split on rows is a split on customers. No customer can be on both sides. The code asserts this.

**Split before EDA and tuning.** If we explore or tune on all the data, our choices are shaped by the test set, and the final test score is no longer a fair estimate.

## How
```python
cutoff = compute_cutoff(tx["InvoiceDate"])
```
- Takes the last date (2011-12-09 12:50) and goes to the next midnight (2011-12-10 00:00, the "end of data"), then subtracts 90 days → **2011-09-11**. Only dates are used, never targets.

```python
past = tx[tx["InvoiceDate"] < cutoff]     # the ONLY input to features
buys = past[~past["is_return"]]           # purchases only
g = buys.groupby("CustomerID")
feat["recency_days"] = (cutoff - g["InvoiceDate"].max()) / day
feat["frequency"]    = g["InvoiceNo"].nunique()
...
feat[TARGET] = _net_spend(tx, cutoff, cutoff + 90 days).reindex(feat.index, fill_value=0)
```
- `past` keeps rows strictly before the cutoff (`<`, not `<=`). Every feature is computed from `past`.
- `groupby("CustomerID")` makes one group per customer. `.max()` / `.nunique()` / `.sum()` turn each group into one number.
- `_net_spend` adds up `LineTotal` (purchases are positive, returns negative) in a date window and clips at 0.
- `.reindex(..., fill_value=0)` gives customers who bought nothing in the window a target of 0.

Features (11 numeric + 1 categorical):

| Feature | Meaning |
|---|---|
| `recency_days` | Days from last purchase to the cutoff |
| `tenure_days` | Days from first purchase to the cutoff |
| `frequency` | Number of purchase invoices |
| `monetary_total` | Total purchase value (£), before returns |
| `monetary_avg_invoice` | Average £ per invoice |
| `n_products` | Distinct products bought |
| `avg_basket_items` | Average units per invoice |
| `avg_days_between_invoices` | Average gap between invoices. **NaN for one-time buyers**, on purpose |
| `return_rate` | Returned £ / purchased £ (can be >1 if they return items bought before Dec 2010) |
| `spend_last_30d`, `spend_last_90d` | Net £ in the last 30/90 days before the cutoff |
| `country` | The customer's most common country |

```python
train, test = split_customers(table)  # train_test_split(test_size=0.2, random_state=42, stratify=target>0)
```
- `stratify` keeps the share of "didn't buy again" customers the same in both sets.

**Leakage tests** (`tests/test_features.py`): add wild fake transactions on or after the cutoff, including one *exactly at* the cutoff, and check that **no feature changes** while the target does. Another test rebuilds the real table with all post-cutoff rows deleted and checks it equals the saved features. Other tests check that the target and ID are not in X, and that train and test share no customer.

## Results (real output)
| Item | Value |
|---|---|
| Cutoff | 2011-09-11 00:00 |
| Feature window | 2010-12-01 08:26 → 2011-09-11 (238,369 rows) |
| Target window | 2011-09-11 → 2011-12-10 (161,286 rows) |
| Customer table | 3,367 rows × 14 columns (ID + 12 features + target) |
| Target = 0 | 1,455 customers (43.2%) |
| Targets clipped from negative to 0 | 30 |
| Customers not in the table | 994 (960 first appear after the cutoff, 34 only had returns before it) |
| Missing values | only `avg_days_between_invoices`: 1,369 (= the 1,369 one-time buyers) |
| Duplicate CustomerID / duplicate feature rows | 0 / 0 |
| Train / test | 2,693 / 674 customers; zero share 0.432 in both; 0 shared customers |
| `pytest` | 21 passed |

## What the results mean
- 43% of customers who bought before the cutoff spent nothing in the next 90 days. The target has a big spike at 0. That shapes the modelling: a model must predict "nothing" well for almost half the customers.
- The only missing values are *meaningful*: you can't have a gap between purchases if you bought once. We'll keep that information with a "was missing" flag in step 6.
- 960 customers appear for the first time after the cutoff. Our model can't predict for them: it is for **existing customers only**. That goes in the limitations.

## Interview line
"I built the target from a time cutoff. Features only use transactions before 11 Sep 2011, and the target is net spend in the 90 days after. A unit test injects fake future transactions and checks that no feature changes."

## Check yourself
1. Why `<` cutoff and not `<=` for the features?
<details><summary>Answer</summary>A transaction at exactly 00:00 on the cutoff day belongs to the target window, which starts at the cutoff and includes it. With <code>&lt;=</code>, that one transaction would count in both the features and the target: a small leak. A test checks this edge case.</details>

2. Why is the target 0 for customers who didn't buy, instead of dropping them?
<details><summary>Answer</summary>"Spent nothing" is a real and very common outcome (43%). If we dropped those customers, the model would only learn from buyers and would over-predict for everyone. Predicting who won't come back is part of the job.</details>

3. Why split *before* doing EDA?
<details><summary>Answer</summary>Anything we learn from the data shapes our choices of features, transforms and models. If we explore the test set, those choices are tuned to it, and the final test score becomes optimistic. The test set has to stay "unseen" until the very end.</details>

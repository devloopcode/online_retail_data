# Stretch — Does the model hold up over time? (earlier cutoff)

Notebook: `notebooks/10_stretch_backtest.ipynb` · Code: `retail.train.backtest_earlier_cutoff` · Results: `reports/metrics.json` → `backtest`

## What
We re-trained the selected model configuration (same hyperparameters, new fit) at an **earlier cutoff, 2011-06-13**, which is 90 days before the main cutoff. Then we used it to predict the **next** period (Sep–Dec 2011) for the 2,693 main training customers. The test set wasn't used.

## Why
- Our train/test split is by **customer**: it tests "new customers, same time period". In real life you predict **the same customers in a future period**. Behaviour can change over time: seasons, a new product line, a recession. A model that only ever saw one period might not carry over.
- *Tiny example:* a model trained in summer has never seen the Christmas rush. It may rank customers correctly but get the *level* of spend wrong.

## How
```python
early_cutoff = main_cutoff - 90 days                                  # 2011-06-13
early = build_customer_table(tx[tx.InvoiceDate < main_cutoff], early_cutoff)
model = clone(selected_model).fit(X_early, y_early)                   # learns Jun→Sep
model.predict(X_now)                                                  # predicts Sep→Dec
```
- `tx[tx.InvoiceDate < main_cutoff]`: the early model's target window (Jun 13 → Sep 11) ends exactly at the main cutoff. So nothing it learns comes from the period it is evaluated on.
- `clone(...)` copies the model's settings without its learned parameters, then we fit it from scratch.
- We evaluate on the main **training** customers, so the test set stays untouched.

## Results (real output)
| Setting | MAE £ | RMSE £ | R² |
|---|---:|---:|---:|
| In-time 5-fold CV (step 7) | 527.77 | 2,405.99 | 0.346 |
| **Trained at 2011-06-13 → predict Sep–Dec** | **523.20** | 2,851.85 | 0.282 |
| Naive rule (last 90 days) on Sep–Dec | 545.46 | 2,292.87 | 0.536 |

- Early table: 2,818 customers, 52.5% with a £0 target, mean target £538.47.
- Total Sep–Dec spend of these customers: actual £1,889,637; predicted by the early model £931,394 (**49%** of actual).

## What the results mean
- **Patterns carry over.** A model trained one quarter earlier gets an MAE (£523.20) about equal to the in-time CV estimate (£527.77), and still beats the naive rule on MAE. The relationship "past spend, recency and frequency → future spend" is stable from summer to autumn.
- **Levels don't.** It forecasts only about half of total spend. It learned from a quieter quarter (52.5% zeros, mean £538) and can't know Sep–Dec is peak season (+46%, step 7). With more than one year of data, you'd add seasonal features or train on the same quarter of the previous year.
- Same trade-off as before: better MAE, worse RMSE/R² than the naive rule.

## Interview line
"I also did an out-of-time check: trained at an earlier cutoff and predicted the next quarter. MAE held up (£523 vs £528 in CV), so the model generalises over time, but it under-forecast the Christmas peak it had never seen."

## Check yourself
1. Why is a customer-level random split not enough to show the model works "over time"?
<details><summary>Answer</summary>All customers share the same cutoff and the same future window, so the test only checks new customers in the same period. It can't reveal changes over time, like seasonality. Training at one time and testing at a later time can.</details>

2. Why must the early model's data stop at the main cutoff?
<details><summary>Answer</summary>We evaluate it on spend after the main cutoff. If its training data included any of that period, it would be learning from the answers it's tested on: time leakage.</details>

3. The early model's MAE is good, but its total forecast is only 49% of actual. How can both be true?
<details><summary>Answer</summary>MAE rewards being close for the typical customer. The total is dominated by the few biggest customers and by the overall level of spend. The model ranks customers and predicts typical ones well, but it learned from a quieter quarter and aims at median-like values, so it under-predicts the seasonal peak and the big spenders.</details>

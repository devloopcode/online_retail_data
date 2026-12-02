# Step 9 — Feature importance

Notebook: `notebooks/09_feature_importance.ipynb` · Code: `retail.train.feature_importance` · Results: `reports/metrics.json` → `permutation_importance` · Figures: `figures/09_permutation_importance.png`, `figures/09_rf_impurity_importance.png`

## What
For the selected model, we shuffled each input feature on the test set, one at a time (20 times each), and measured how much the test MAE went up. That's **permutation importance**. For comparison, we also showed a RandomForest's **built-in (impurity) importance**.

## Why
- Interviewers and business users will ask: "What drives the prediction?" A good answer builds trust and catches bugs.
  - *Bug example:* if a feature like `customer_id` or a post-cutoff column came out on top, that would signal leakage.
- **Why permutation instead of built-in?** Built-in tree importance is computed on *training* data and counts how often a feature was used to split. It favours continuous columns with many split points, and it can't tell you that a feature is useless. Permutation importance is measured on *unseen* data, in *our* metric (MAE in £).
- **Why on the test set?** Importance on training data can reward features the model overfits to. The prompt asked for test-set importance. It explains the already-fixed model and changes nothing about it.

## How
```python
permutation_importance(model, X_test, y_test, scoring="neg_mean_absolute_error",
                       n_repeats=20, random_state=42)
```
- Start with the model's normal test MAE (£724.54).
- For one feature: randomly shuffle that column across customers. This breaks its link with the target but keeps its distribution. Predict again and measure the new MAE.
- Importance = new MAE − normal MAE. Repeat 20 times with different shuffles, then report the mean and the std.
- Because `model` is the whole pipeline, we shuffle the 12 *original* columns. `country` is one feature, not four one-hot columns. With 12 features, the "top 15" chart shows all of them.
- Built-in comparison: `rf.named_steps["model"].feature_importances_`, the share of the total squared-error reduction from each transformed column in the training trees. (scikit-learn's HistGradientBoosting has no built-in importance, so we use the tuned RandomForest from step 7.)

## Results (real output)
| Rank | Feature | Test MAE increase (£) | Std (£) | RF impurity rank |
|---:|---|---:|---:|---:|
| 1 | monetary_total | 163.11 | 11.95 | 1 |
| 2 | spend_last_90d | 72.77 | 8.58 | 2 |
| 3 | recency_days | 22.25 | 10.36 | 5 |
| 4 | frequency | 21.91 | 2.21 | 4 |
| 5 | spend_last_30d | 13.57 | 3.28 | 3 |
| 6 | avg_days_between_invoices | 13.36 | 5.16 | 8 |
| 7 | n_products | 13.21 | 4.78 | 7 |
| 8 | monetary_avg_invoice | 10.40 | 5.85 | 6 |
| 9 | tenure_days | 9.32 | 3.22 | 10 |
| 10 | return_rate | 0.56 | 0.28 | 11 |
| 11 | country | −0.23 | 0.12 | 12 |
| 12 | avg_basket_items | −1.57 | 0.38 | 9 |

RF impurity shares: `monetary_total` 0.413, `spend_last_90d` 0.357, `spend_last_30d` 0.092, `frequency` 0.051, `recency_days` 0.033, every country column 0.000.

## What the results mean
- **Past money is what the model uses most.** Without `monetary_total`, test MAE would rise by about £163 (+23%). Then come last-quarter spend, recency and frequency. That's the classic RFM idea (Recency, Frequency, Monetary), now measured.
- **Some features add nothing:** `return_rate`, `country` and `avg_basket_items` are within noise of zero. A slightly negative value means shuffling made no real difference (or helped by chance). A simpler model without them would likely do about as well.
- **Nothing suspicious tops the list.** No ID and no post-cutoff column, which is consistent with the leakage tests.
- **The two methods agree on the top 2** but reorder the middle. Impurity ranks `spend_last_30d` 3rd and `avg_basket_items` 9th, while permutation puts `avg_basket_items` last.
- ⚠️ **Correlated features share credit.** `recency_days`, `spend_last_30d` and `spend_last_90d` overlap a lot. When one is shuffled, the others still carry similar information, so each one alone looks less important than the group.
- ⚠️ **Importance ≠ causation.** It describes what the model relies on, not what would change customer behaviour.

## Interview line
"Permutation importance on the test set shows the model mostly relies on past spend: shuffling total spend raises MAE by £163. Country and return rate add nothing. I prefer it to built-in tree importance because it's measured on unseen data in the metric I care about, and it can show that a feature is useless."

## Check yourself
1. How is permutation importance computed, in one sentence?
<details><summary>Answer</summary>Shuffle one feature's values across rows, re-score the model, and report how much the error increases. Repeat a few times and average.</details>

2. Give two reasons built-in (impurity) tree importance can be misleading.
<details><summary>Answer</summary>(1) It's computed on training data, so it can reward features the model overfits to. (2) It favours continuous or high-cardinality features with many possible split points. It also can't be negative, so it never says "useless".</details>

3. <code>spend_last_30d</code> has a modest permutation importance (£13.57). Does that mean recent spend doesn't matter?
<details><summary>Answer</summary>No. It overlaps strongly with <code>spend_last_90d</code> and <code>recency_days</code>. When it's shuffled, those features still carry most of the same information. A group of correlated features can matter a lot even if each one alone looks modest.</details>

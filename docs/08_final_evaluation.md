# Step 8 — Final evaluation on the test set (once)

Notebook: `notebooks/08_final_evaluation.ipynb` · Code: `retail.train.final_evaluation`, `retail.evaluate` · Results: `reports/metrics.json` → `final` · Figures: `figures/08_*.png`

## What
We took the model chosen in step 7, **HistGradientBoosting (MAE loss)**, without any further changes. We scored it on the 674 test customers. For reference we also scored the two baselines, which involve no choices. Then we compared train vs CV vs test.

## Why
- The CV score was used to *choose* the model, so it's slightly optimistic: we picked the winner of a contest that luck can influence. The test set is the only fair estimate left.
- **Only once:** if we looked at the test score, changed the model and looked again, the test set would become a second validation set, and its score would be optimistic too.
- *Tiny example:* try 20 random models on the same test set and one will look good by chance. Report that one, and you report luck.
- **Train vs CV vs test** shows overfitting: if train error is much lower than CV/test error, the model memorised the training data.

**How we enforce "once":** the test file can only be read through `retail.features.load_test_set(purpose)`. Every call is written to `reports/test_set_access.log` with the purpose and the calling function. Only `final_evaluation` (step 8) and the importance step (step 9, the same fixed model) call it. Model selection code never does. Re-running the notebook re-computes the same numbers for the same model. It doesn't make any new decision.

## How
```python
sel = joblib.load(SELECTED_FILE)                       # model fixed in step 7
X_test, y_test = split_xy(load_test_set("step 8: final evaluation"))
regression_metrics(y_test, sel["model"].predict(X_test))   # MAE, RMSE, R²
```
- `regression_metrics` computes MAE (average |error| in £), RMSE (square root of the average squared error, which punishes big misses) and R² (share of variance explained: 1 is perfect, 0 is no better than predicting the mean).

## Results (real output)
| Model | MAE train | MAE CV | **MAE test** | RMSE test | R² test |
|---|---:|---:|---:|---:|---:|
| **HistGradientBoosting (MAE loss)** | 495.26 | 527.77 | **724.54** | 5,007.03 | 0.218 |
| Baseline: last 90 days | 545.46 | 545.39 | 737.08 | 3,845.94 | 0.539 |
| Baseline: train median | 686.93 | 687.15 | 974.78 | 5,722.54 | −0.021 |

- Test MAE: model is **1.7% lower** than the naive rule and **25.7% lower** than the median baseline.
- Median absolute error on test: **£183.58** (half of the customers are predicted within £184).
- MAE on test customers who spent £0: £142.24. On customers who spent > £0: £1,166.96.
- Total test spend: actual £667,986.89, predicted £326,085.99.
- 45.4% of test customers are under-predicted. Median residual £0.00, mean residual £507.27.

**Why test MAE (£725) is higher than CV MAE (£528)** — checked in §8.3:
| | Train | Test |
|---|---:|---:|
| Mean target | £701.69 | £991.08 |
| Median target | £164.96 | £186.92 |
| Share zero | 0.432 | 0.432 |
| Customers ≥ £10k (per 1,000) | 21 (7.8) | 8 (11.9) |
| Largest target | £103,273.99 | £124,206.55 |

- The baselines got worse by the same amount, and they can't overfit (they learn almost nothing).
- 8 test customers (≥ £10k) cause **46%** of the model's test error. The largest test customer spent £124,206.55, but the largest prediction is £9,851.79.
- Without those 8, test MAE is £394.81 (naive rule £460.58).
- ⇒ The jump is **sample composition** (more giants in the test set), not overfitting. Train → CV is only £495 → £528.

Figures: `08_scores_train_cv_test.png`, `08_pred_vs_actual.png`, `08_residuals_vs_pred.png`, `08_residual_hist.png`.

## What the results mean
- **For a typical customer, the model is useful.** It's the best of the three on MAE and has a median error of £184. It's good at spotting who *won't* buy (error £142 on zero-spend customers).
- **For big customers and total revenue, it isn't.** It never predicts more than about £10k, and its total forecast is about half of actual spend. Use it to rank or segment customers, not to forecast revenue.
- **The naive rule is better on RMSE and R²** (0.539 vs 0.218), because it copies big customers' recent spend, and big customers dominate squared errors. Which is "better" depends on the use case. We chose MAE before seeing the test set, so we report it as the main result. We don't switch metrics now.
- With 674 test customers and a few giants, single-number test scores are noisy. Small differences, like 1.7%, shouldn't be over-sold.

## Interview line
"On the untouched test set the model got an MAE of £725, slightly better than the naive 'same as last quarter' rule (£737) and 26% better than predicting the median. Test error is higher than CV mainly because the test set has more £10k+ customers, and the baselines jumped by the same amount, so it isn't overfitting."

## Check yourself
1. Test MAE is £725 but CV MAE was £528. Why don't we conclude the model overfits?
<details><summary>Answer</summary>The baselines, which can't overfit, got worse by a similar amount (£545 → £737). The train → CV gap is small (£495 → £528). The test set contains proportionally more £10k+ customers (11.9 vs 7.8 per 1,000), and 8 of them cause 46% of the test error. The test sample is harder, but the model isn't memorising.</details>

2. Why not switch to the naive baseline now, since it has a better test R²?
<details><summary>Answer</summary>We fixed MAE as the main metric and the selection rule before seeing the test set. Changing the decision after looking at test results turns the test set into a validation set, and its score is no longer an unbiased estimate. We report the trade-off honestly instead.</details>

3. Why is the model's total predicted spend (£326k) so far below the actual (£668k)?
<details><summary>Answer</summary>A model trained on absolute error predicts something like the conditional median, not the mean. For a skewed target, the median is far below the mean, especially for big customers, whose spend it heavily under-predicts. Summing medians doesn't give the total.</details>

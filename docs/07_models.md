# Step 7 — Baselines, models and cross-validated tuning

Notebook: `notebooks/07_models.ipynb` · Code: `src/retail/train.py` (`run_cv_comparison`, `select_model`) · Results: `reports/cv_results.csv`, `reports/metrics.json` → `cv_comparison` · Figure: `figures/07_cv_comparison.png`

## What
We scored two baselines and seven tuned models with the **same 5 cross-validation folds of the training set**. MAE was the main metric, with RMSE and R² also reported. We picked the model with the lowest CV MAE. The test set was not used.

## Why
- **Baselines first.** "MAE = £528" sounds like nothing until you know that "predict the median for everyone" gives £687 and "next 90 days = last 90 days" gives £545. A model that can't beat a one-line rule isn't worth deploying.
- **Cross-validation instead of one validation split.** With 2,693 customers, one 20% validation split is about 540 customers. Whether a few £10k+ customers land in it changes the score a lot. Five folds give five scores, so we see both the average and how much it jumps around (std).
- **Tune on CV, never on test.** If we tried 50 settings and kept the best *test* score, that score would be optimistic: we would have chosen the luckiest one.
- *Tiny example:* our fold MAEs for the baseline range from £448 to £664. One split could have told us anything in that range.

## How
```python
search = RandomizedSearchCV(model, param_distributions, n_iter=12,
                            cv=KFold(5, shuffle=True, random_state=42),
                            scoring={"mae": "neg_mean_absolute_error",
                                     "rmse": "neg_root_mean_squared_error", "r2": "r2"},
                            refit="mae", random_state=42)
search.fit(X_train, y_train)
```
- `RandomizedSearchCV` tries 12 random hyperparameter combinations from the lists we give it, instead of every combination. That's faster, and usually as good for small grids.
- Each combination is trained on 4 folds and scored on the 5th, five times. The **mean** score decides.
- sklearn always *maximises* scores, so errors are given as negatives (`neg_mean_absolute_error`). We flip the sign when reporting.
- `refit="mae"`: after the search, the best setting (by MAE) is re-trained on all training data.
- The model passed in is the **full pipeline** (preprocessing + regressor). So imputation and scaling are re-fitted inside every fold, with no leakage between folds.
- Baselines: `DummyRegressor(strategy="median")` predicts the training median. `LastPeriodRule` returns the `spend_last_90d` column. Both are scored with `cross_validate` on the same folds.

## Results (real output, 5-fold CV on 2,693 training customers)
| Model | CV MAE £ (± std) | CV RMSE £ | CV R² | Train MAE £ |
|---|---:|---:|---:|---:|
| **HistGradientBoosting (MAE loss)** — selected | **527.77** (± 120.44) | 2,405.99 | 0.35 | 495.26 |
| Baseline: last 90 days | 545.39 (± 83.72) | 2,038.95 | 0.40 | 545.46 |
| RandomForest (log target) | 548.11 (± 109.90) | 2,451.38 | 0.29 | 453.31 |
| HistGradientBoosting (log target) | 551.79 (± 102.38) | 2,432.47 | 0.25 | 408.68 |
| RandomForest | 573.52 (± 98.71) | 2,378.70 | 0.32 | 489.69 |
| Ridge (log target) | 579.81 (± 108.49) | 2,511.97 | 0.19 | 578.22 |
| HistGradientBoosting | 602.15 (± 105.13) | 2,408.68 | 0.29 | 474.71 |
| Baseline: train median | 687.15 (± 133.26) | 2,928.77 | −0.07 | 686.93 |
| Ridge | 827.26 (± 79.75) | 2,624.87 | 0.12 | 808.11 |

Selected hyperparameters: `learning_rate=0.05, max_iter=400, max_leaf_nodes=7, min_samples_leaf=10, l2_regularization=0.0`.

## The investigation (results looked "too bad")
In the first run, with only the six original models, **no model beat the naive baseline** on CV MAE. The best was £548.11 vs £545.39. Following the project rule, we suspected a bug and checked:
1. **Leakage / wrong columns?** The target is not in X, and X has exactly the 12 planned features. ✔
2. **Where do errors come from?** Out-of-fold errors by size of the true target:

| True target | Customers | RF (log) | HGB | HGB (MAE loss) | Baseline |
|---|---:|---:|---:|---:|---:|
| £0 | 1,164 | 44 | 365 | 158 | 173 |
| £0–500 | 696 | 226 | 216 | 210 | 246 |
| £500–2k | 665 | 785 | 579 | 601 | 670 |
| £2k–10k | 147 | 2,383 | 2,079 | 2,047 | 2,053 |
| £10k+ | 21 | 18,859 | 16,921 | 18,586 | 16,621 |

   The **21 customers with ≥ £10k cause 24% of the baseline's total error**. Whoever gets the giants right wins on MAE.
3. **Seasonality.** Training customers spent £1,889,637 in the target window (Sep–Dec) vs £1,297,450 in the 90 days before. That's **+46%**, because it's the Christmas season. The log-target RandomForest predicted a total of only £678,669: the log target shrinks predictions toward a "typical" customer (see step 6).
4. **Mismatch between training loss and metric.** Ridge, RF and HGB minimise *squared* error (or squared error on log scale), but we judge them on *absolute* error. We added `HistGradientBoostingRegressor(loss="absolute_error")`, which minimises exactly what MAE measures. It became the best model at **£527.77**. This decision used training CV only and is logged in `reports/decision_log.md`.

Per-fold MAE (£): baseline 527.5 / 618.7 / 663.8 / 448.4 / 468.5 vs selected 461.5 / 679.8 / 667.3 / 405.6 / 424.6. The model wins 3 of 5 folds.

## What the results mean
- The selected model beats the median baseline clearly (**23.2% lower MAE**) and the naive rule only slightly (**3.2% lower MAE**). That gap of £17.62 is much smaller than the fold-to-fold std (±£120.44), so the evidence that it beats the naive rule is weak.
- On RMSE and R², the naive rule is *better* (R² 0.40 vs 0.35). An MAE-trained model aims at the typical (median-like) customer and gives up on the extremes. So the "best" model depends on the business question:
  - "How far off are we for a typical customer?" → the MAE model.
  - "What's the total revenue next quarter?" → neither. MAE-trained and log models under-predict totals.
- Ridge on the raw target is worst. A straight line in log-features can't fit a target with a £100k tail.
- The honest summary: **customer spend is noisy and seasonal, and "keep doing what you did" is a very strong rule.** Recognising that is a real result, not a failure.

## Interview line
"A naive 'same as last quarter' rule was a tough baseline. When no model beat it, I checked for leakage, broke errors down by customer size, found the loss–metric mismatch, and trained a gradient-boosting model on absolute error. It wins on MAE by about 3%, but loses on RMSE, and I report both."

## Check yourself
1. Why are scores negative in scikit-learn's scoring names, like <code>neg_mean_absolute_error</code>?
<details><summary>Answer</summary>sklearn's search tools always pick the <em>highest</em> score. For errors, lower is better, so sklearn uses the negative error. Maximising −MAE is the same as minimising MAE.</details>

2. Why can a model trained with squared-error loss lose on MAE to a simple rule?
<details><summary>Answer</summary>Squared error pushes predictions toward the conditional <em>mean</em>, which a few huge customers pull up, so most customers get over-predicted. MAE is minimised by the conditional <em>median</em>. Train on one and judge on the other, and you are optimising the wrong thing.</details>

3. The selected model's CV MAE is £527.77 ± £120.44. Can we say for sure it's better than the £545.39 baseline?
<details><summary>Answer</summary>No. The difference (£17.62) is much smaller than the fold-to-fold variation, and the model wins only 3 of 5 folds. It's slightly better on average, not clearly better. That's why we also report RMSE and R², where the baseline wins.</details>

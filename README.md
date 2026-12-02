# Predicting 90-day customer spend (UCI Online Retail)

**Tabular regression · pandas · scikit-learn · Streamlit**

For each existing customer of a UK online gift retailer, predict their **net spend in the next 90 days**, using only their behaviour before a cutoff date. It's built step by step, with leakage tests, honest baselines and a plain-language explanation of every step in [`docs/`](docs/00_project_overview.md).

> **Result in one line:** gradient boosting trained on absolute error reaches a **test MAE of £724.54**. That's **25.7% better** than predicting the median, but only **1.7% better** than the naive rule "next 90 days = last 90 days". The naive rule wins on RMSE and R², so customer spend here is noisy, seasonal and very persistent.

---

## 1. Problem and data
- **Data:** [UCI Online Retail](https://archive.ics.uci.edu/dataset/352) (id 352), loaded with `ucimlrepo`. 541,909 invoice lines, 2010-12-01 → 2011-12-09, 38 countries (mostly UK), many wholesale customers.
- **Question:** how much will each customer spend in the next 90 days? This is useful for targeting, retention and prioritising accounts.

## 2. Target design (no time leakage)
```
2010-12-01 ──── features (strictly before cutoff) ────┤ 2011-09-11 ├── target: net £ in next 90 days ──┤ 2011-12-10
```
- **Cutoff** = end of data − 90 days = **2011-09-11**, computed from dates only.
- **Features** (12): recency, tenure, frequency, total and average spend, distinct products, basket size, average days between orders, return rate, spend in the last 30/90 days, country. All are computed from transactions **before** the cutoff.
- **Target:** net spend (purchases − returns) in the 90 days after the cutoff, clipped at £0. It's £0 if the customer didn't buy.
- **Rows:** one per customer with a purchase before the cutoff → **3,367 customers**. 43.2% have a £0 target.
- **Split:** 80/20 by customer (**2,693 train / 674 test**), `random_state=42`, stratified on "bought again".
- Unit tests inject fake transactions on and after the cutoff and check that no feature changes (`tests/test_features.py`).

## 3. Cleaning summary
Full details and the alternatives considered are in [`reports/decision_log.md`](reports/decision_log.md).

| Step | Rows before | Rows after | Removed |
|---|---:|---:|---:|
| Drop missing `CustomerID` | 541,909 | 406,829 | 135,080 |
| Drop `UnitPrice <= 0` | 406,829 | 406,789 | 40 |
| Drop non-product codes (postage, carriage, manual, discount, commission, bank charges) | 406,789 | 404,879 | 1,910 |
| Drop 2 typo orders (≥10,000 units) + their cancellations | 404,879 | 404,875 | 4 |
| Keep returns, flag `is_return` | 404,875 | 404,875 | 0 |
| Drop exact duplicates | 404,875 | 399,655 | 5,220 |

994 customers have no purchase before the cutoff (960 first appear after it), so they aren't in the table. The model is for existing customers only.

## 4. Key EDA findings (training set only)
![Target distribution](figures/05_target_distribution.png)
- **43.2%** of training customers spend £0. The rest have a long tail: median £164.96, max £103,273.99, skewness 22.82 (−0.08 after `log1p`). The top 1% hold 31.3% of all spend.
- Strongest rank correlations with the target: `monetary_total` 0.52, `frequency` 0.49, `n_products` 0.45, `spend_last_90d` 0.43, `recency_days` −0.36.
- Recency strongly predicts "buys again": 26.2% zero spend for customers who bought in the last 30 days vs 63.8% for 180+ days.
- The only missing feature (`avg_days_between_invoices`) is missing exactly for one-time buyers, so it gets a "was missing" flag.

## 5. Model comparison (5-fold CV on the training set)
Preprocessing: `ColumnTransformer` (missing flags → median imputation → log1p → scaling; one-hot country with rare values grouped) inside a `Pipeline`. Tuning: `RandomizedSearchCV` (12 draws per model).

| Model | CV MAE £ (± std) | CV RMSE £ | CV R² |
|---|---:|---:|---:|
| **HistGradientBoosting (MAE loss)** ✔ selected | **527.77** (± 120.44) | 2,405.99 | 0.346 |
| Baseline: last 90 days | 545.39 (± 83.72) | 2,038.95 | 0.399 |
| RandomForest (log target) | 548.11 (± 109.90) | 2,451.38 | 0.285 |
| HistGradientBoosting (log target) | 551.79 (± 102.38) | 2,432.47 | 0.253 |
| RandomForest | 573.52 (± 98.71) | 2,378.70 | 0.322 |
| Ridge (log target) | 579.81 (± 108.49) | 2,511.97 | 0.193 |
| HistGradientBoosting | 602.15 (± 105.13) | 2,408.68 | 0.293 |
| Baseline: train median | 687.15 (± 133.26) | 2,928.77 | −0.069 |
| Ridge | 827.26 (± 79.75) | 2,624.87 | 0.124 |

At first, no model beat the naive rule. The investigation ([docs/07](docs/07_models.md)) found no leakage. It found three things: 21 customers with £10k+ cause 24% of the error, Sep–Dec is peak season (+46% spend), and the models minimised squared error while being judged on absolute error. Adding a model trained on absolute error fixed that mismatch. This decision used training CV only.

## 6. Test results (evaluated once)
| Model | MAE train | MAE CV | **MAE test** | RMSE test | R² test |
|---|---:|---:|---:|---:|---:|
| **HistGradientBoosting (MAE loss)** | 495.26 | 527.77 | **724.54** | 5,007.03 | 0.218 |
| Baseline: last 90 days | 545.46 | 545.39 | 737.08 | 3,845.94 | 0.539 |
| Baseline: train median | 686.93 | 687.15 | 974.78 | 5,722.54 | −0.021 |

![Train vs CV vs test](figures/08_scores_train_cv_test.png)

- Median absolute error on test: **£183.58**.
- Test MAE is higher than CV for **all** rows, including the baselines, which can't overfit. The test set has more £10k+ customers (8, or 11.9 per 1,000, vs 7.8 per 1,000 in train), and those 8 cause 46% of the model's test error. So the gap is sample composition, not overfitting (train → CV is only £495 → £528).
- The model predicts £326,085.99 in total vs £667,986.89 actual. It aims at the *typical* customer and under-predicts big spenders.

**What drives predictions** (permutation importance on test, increase in MAE when shuffled): `monetary_total` +£163.11, `spend_last_90d` +£72.77, `recency_days` +£22.25, `frequency` +£21.91. `country`, `return_rate` and `avg_basket_items` ≈ 0.

![Permutation importance](figures/09_permutation_importance.png)

**Out-of-time check (stretch):** trained at an earlier cutoff (2011-06-13) and predicting Sep–Dec for the training customers, the model gets MAE £523.20 (naive rule £545.46). Patterns carry over, but it forecasts only 49% of the total because it never saw the Christmas peak.

## 7. Limitations
- **Small gain over the naive rule** (1.7% on test MAE), within the noise of the fold-to-fold spread (± £120.44). The naive rule is better on RMSE and R².
- **Not a revenue forecaster:** an MAE-trained model under-predicts totals (about half of actual) and big customers (the largest prediction is about £10k vs a largest actual of £124,206.55).
- **One year of data, one cutoff:** seasonality can't be learned. Sep–Dec is a peak the model didn't see.
- **Existing customers only:** 960 new customers after the cutoff can't be scored.
- Predictions can dip slightly below £0 (the app clips them for display).
- A small test set (674) with a few huge customers makes test scores noisy.

**Next steps:** a two-part model (probability of buying × amount if buying), quantile regression for prediction ranges, seasonal features with more history, and special handling of the largest accounts.

## 8. How to run
```bash
python3 -m venv .venv && source .venv/bin/activate     # Python 3.11+ (built with 3.13.7)
pip install -r requirements.txt                          # pinned versions + this package (-e .)

python -m retail.train            # download → clean → features → CV → test → save (≈1–2 min)
pytest                            # leakage + cleaning tests
streamlit run app/streamlit_app.py

# re-run any notebook top to bottom
jupyter nbconvert --to notebook --execute --inplace notebooks/01_load_inspect.ipynb
```
Data is downloaded automatically with `ucimlrepo` into `data/raw/` and is never committed. If the download fails, put the `.xlsx` from the UCI page in `data/raw/`.

## 9. Repository map
| Path | Contents |
|---|---|
| `src/retail/` | `config`, `data`, `clean`, `features`, `pipeline`, `train`, `evaluate` |
| `notebooks/01–09` | One notebook per step (+ `10_stretch_backtest`) |
| `docs/` | Plain-language write-up of every step, [glossary](docs/glossary.md), [interview Q&A](docs/interview_qa.md) |
| `reports/` | `metrics.json` (all scores, written by code), `decision_log.md`, `cv_results.csv`, `test_set_access.log` |
| `figures/` | All plots |
| `models/` | `metadata.json` (+ `spend_model.joblib`, rebuilt by `train.py`) |
| `tests/` | `test_features.py` (leakage), `test_clean.py` |

Every number in this README comes from `reports/metrics.json`, `reports/decision_log.md` or notebook output.

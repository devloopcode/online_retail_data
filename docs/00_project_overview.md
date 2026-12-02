# 00 — Project overview

## The problem in one sentence
For each existing customer of a UK online gift retailer, **predict how much they will spend in the next 90 days**, using only what they did before "today".

Why a business cares: knowing who will spend (and who won't) tells you where to send marketing, which customers to call, and who might be slipping away.

## The data
- **UCI Online Retail** (dataset id 352), downloaded with `ucimlrepo`.
- 541,909 rows. Each row is **one product line on one invoice**: `InvoiceNo, StockCode, Description, Quantity, InvoiceDate, UnitPrice, CustomerID, Country`.
- Dates: 2010-12-01 to 2011-12-09. 4,372 customer IDs, 38 countries, mostly UK. Many customers are small shops buying wholesale.
- The data is never committed to git (`.gitignore` has `data/`).

## Turning transactions into a regression problem
The raw data has no target column. We build one with a **cutoff date**:

```
2010-12-01 ─────────── features ───────────┤ cutoff 2011-09-11 ├──── target (90 days) ────┤ 2011-12-10
              everything a customer did      |                   |  net spend (£) in this    |
              BEFORE the cutoff               |                   |  window, 0 if no purchase |
```

- **Cutoff** = end of data − 90 days = **2011-09-11**. It's computed from the dates, never chosen by looking at results.
- **Features**: computed only from transactions strictly before the cutoff. These are recency, frequency, total and average spend, tenure, distinct products, basket size, return rate, spend in the last 30/90 days, and country.
- **Target**: net spend (purchases − returns) in [cutoff, cutoff + 90 days), clipped at £0.
- **Rows**: one per customer with at least one purchase before the cutoff → **3,367 customers**.
- **Split**: 80/20 by customer (2,693 train / 674 test), `random_state=42`.

That's **tabular regression**: one row per customer, a number to predict.

## What we found (short version)
- 43% of customers spend £0 in the next 90 days, and spend is extremely skewed: the top 1% hold 31% of the money.
- A naive rule, "next 90 days = last 90 days", is a strong baseline.
- The best model, gradient boosting trained to minimise absolute error, beats it slightly on MAE: test **£724.54 vs £737.08**. It beats "predict the median" by 25.7%. It loses on RMSE/R², because it under-predicts the few huge customers.
- Past spend (`monetary_total`, `spend_last_90d`) drives the predictions. An out-of-time check (training one quarter earlier) shows the model holds up on MAE but under-forecasts the Christmas peak.

All numbers come from `reports/metrics.json` and `reports/decision_log.md`.

## Map of the repository
| Path | What's there |
|---|---|
| `src/retail/config.py` | Paths, `RANDOM_STATE=42`, 90-day horizon, `compute_cutoff` |
| `src/retail/data.py` | `load_raw()`: download with ucimlrepo, cache, set types |
| `src/retail/clean.py` | Cleaning functions, each returning `(df, log_entry)`; writes the decision log |
| `src/retail/features.py` | `build_customer_table` (features + target from a cutoff), `split_customers`, `load_test_set` |
| `src/retail/pipeline.py` | `ColumnTransformer` (missing flags → impute → log1p → scale; one-hot) and `make_model` |
| `src/retail/train.py` | Baselines, models, CV tuning, final evaluation, importance, save, backtest. CLI: `python -m retail.train` |
| `src/retail/evaluate.py` | Metrics (MAE, RMSE, R²) and plot helpers |
| `notebooks/01…09` | One notebook per step, telling the story (`10_stretch_backtest` is the stretch goal) |
| `tests/` | Leakage tests (`test_features.py`) and cleaning tests (`test_clean.py`) |
| `reports/decision_log.md` | Every data decision with row counts and the alternatives considered |
| `reports/metrics.json` | Every score, written by code |
| `reports/cv_results.csv` | Full CV comparison table |
| `reports/test_set_access.log` | Every time the test set was read, and why |
| `figures/` | All plots (dpi=150) |
| `models/` | `spend_model.joblib` (not in git) + `metadata.json` |
| `app/streamlit_app.py` | Demo app |
| `docs/` | These explanations, the glossary and interview Q&A |

## The steps (read the docs in this order)
1. [Load and inspect](01_load_inspect.md)
2. [Clean](02_clean.md)
3. [Duplicates](03_duplicates.md)
4. [Customer table and split](04_customer_table_split.md) ← the most important design step
5. [EDA (training set only)](05_eda.md)
6. [Preprocessing pipeline](06_preprocessing.md)
7. [Baselines, models, CV tuning](07_models.md)
8. [Final test evaluation](08_final_evaluation.md)
9. [Feature importance](09_feature_importance.md)
10. [Saving and the app](10_app_and_saving.md)
11. [Stretch: out-of-time backtest](11_stretch_backtest.md)

Also: [glossary](glossary.md) · [interview Q&A](interview_qa.md)

## Interview line
"I turned a year of raw invoice lines into a customer-level regression problem with a time cutoff, so the model only sees the past and predicts the next 90 days of spend. I kept leakage out with tests, and compared against honest baselines."

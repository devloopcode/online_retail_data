# Glossary

Every ML or data term used in this project: 1–2 sentences, plus a tiny example. Alphabetical.

**Aggregation (groupby)** — Turning many rows into one summary row per group. *Example:* 12 invoice lines of customer 12347 → one row with `frequency = 5`.

**Baseline** — The simplest reasonable prediction method, used as a yardstick. A model is only useful if it beats it. *Example:* "predict the training median (£164.96) for everyone".

**Categorical feature** — A feature whose values are labels, not numbers. *Example:* `country = "France"`.

**Clipping** — Forcing values into a range. *Example:* a net spend of −£40 (more returns than purchases) is clipped to £0.

**ColumnTransformer** — A scikit-learn tool that applies different preprocessing to different columns and glues the results together. *Example:* scale the numeric columns, one-hot encode `country`.

**Conditional mean / median** — The average (or middle value) of the target *for customers with given features*. Squared-error models aim at the mean, absolute-error models at the median. *Example:* for customers like X, the median spend might be £300 and the mean £900.

**Correlation (Pearson / Spearman)** — A number from −1 to +1 for how two variables move together. Pearson uses raw values, Spearman uses ranks (robust to outliers). *Example:* Spearman(`monetary_total`, target) = 0.52.

**Correlation ≠ causation** — Two things moving together doesn't mean one causes the other. *Example:* big past spenders spend more later, but making someone spend today won't necessarily raise future spend. Both depend on the size of their business.

**Cross-validation (k-fold CV)** — Split the training data into k parts. Train on k−1, score on the remaining one, repeat k times, and average. *Example:* 5-fold CV gives 5 MAE scores, mean £527.77.

**Cutoff date** — The moment that splits "past" (features) from "future" (target). *Example:* 2011-09-11.

**Data leakage** — When information the model wouldn't have at prediction time sneaks into training. Scores look great but fail in real use. *Example:* computing "total spend" over the whole year, including the 90 days we want to predict.

**Decision log** — A written record of every data decision, with row counts and the alternatives considered. *Example:* "Drop rows with missing CustomerID: 541,909 → 406,829."

**Deterministic / random seed** — Fixing `random_state=42` so random steps (splits, shuffles, trees) give the same result every run. *Example:* the train/test split is identical on every machine.

**Duplicate (exact / near)** — An exact duplicate equals another row in every column. A near-duplicate differs only in an ID. *Example:* the same line on invoices 554560 and 554561.

**EDA (exploratory data analysis)** — Looking at distributions, relationships and missing values before modelling. *Example:* the histogram showing 43% zero targets.

**Feature** — An input column the model uses to predict. *Example:* `recency_days`.

**Feature engineering** — Creating features from raw data. *Example:* computing `return_rate` = returned £ / purchased £.

**Gradient boosting (HistGradientBoosting)** — Builds many small decision trees one after another. Each new tree fixes the errors of the previous ones. "Hist" means numbers are first grouped into bins, which makes it fast. *Example:* 400 trees with 7 leaves each.

**Hyperparameter** — A setting chosen *before* training, not learned from data. *Example:* `learning_rate=0.05`, `alpha` in Ridge.

**Hyperparameter tuning (RandomizedSearchCV)** — Trying several hyperparameter combinations and keeping the one with the best CV score. "Randomized" samples a fixed number of combinations instead of all of them. *Example:* 12 combinations × 5 folds.

**Imputation** — Filling missing values. *Example:* missing `avg_days_between_invoices` → training median 46.45 days.

**Infrequent category** — Grouping rare category values into one bucket. *Example:* countries with fewer than 20 training customers → `infrequent_sklearn`.

**joblib** — A library for saving and loading Python objects (like a fitted pipeline) to a file. *Example:* `models/spend_model.joblib`.

**Loss function** — What a model minimises while training. *Example:* `loss="absolute_error"` makes gradient boosting minimise |actual − predicted|.

**log1p / expm1** — log1p(x) = log(1 + x). It squashes large values and works at 0. expm1 is its inverse. *Example:* log1p(£0) = 0, log1p(£1,000) ≈ 6.9.

**MAE (mean absolute error)** — Average of |actual − predicted|, in £. Our main metric. *Example:* MAE £724.54 = off by about £725 per customer on average.

**Median absolute error** — The middle value of |actual − predicted|. Half the customers have a smaller error. *Example:* £183.58 on test.

**Missing indicator ("was missing" flag)** — A 0/1 column saying whether a value was missing before imputation. *Example:* 1 for one-time buyers.

**Model selection** — Choosing which trained model to use, here by lowest CV MAE. *Example:* HistGradientBoosting (MAE loss).

**Net spend** — Purchases minus returns. *Example:* bought £100, returned £20 → net £80.

**One-hot encoding** — Turning one categorical column into several 0/1 columns, one per value. *Example:* `country=France` → `country_France=1`, the others 0.

**Out-of-time validation (backtest)** — Train on an earlier period, test on a later one, to check that the model holds up over time. *Example:* trained at 2011-06-13, predicted Sep–Dec.

**Outlier** — A value far from most others. It can be an error or real. *Example:* a £100k customer (real) vs an 80,995-unit order cancelled in minutes (error).

**Overfitting** — The model memorises training data and does worse on new data. You see it when train error is much lower than validation/test error. *Example:* train MAE £495 vs CV £528 is a small gap, so mild at most.

**Permutation importance** — How much the score gets worse when one feature's values are shuffled. *Example:* shuffling `monetary_total` raises test MAE by £163.

**Impurity (built-in) importance** — A tree model's own count of how much each feature reduced error during training. It's biased toward continuous features and computed on training data. *Example:* RF gives `monetary_total` 0.413.

**Pipeline** — A scikit-learn object that chains preprocessing and a model, so `fit` and `predict` run every step in order. *Example:* impute → scale → model.

**R² (coefficient of determination)** — Share of the target's variance explained. 1 is perfect, 0 is no better than predicting the mean, below 0 is worse. *Example:* test R² 0.218.

**Random forest** — Many decision trees, each trained on a random sample of rows and features. Their predictions are averaged. *Example:* 200 trees.

**Recency / Frequency / Monetary (RFM)** — The classic customer-value trio: how recently, how often, how much. *Example:* recency 30 days, 4 invoices, £1,500.

**Regression** — Predicting a number, as opposed to a class. *Example:* £ spend.

**Regularisation** — A penalty that keeps a model simple, to avoid overfitting. *Example:* Ridge's `alpha`.

**remainder="drop"** — A ColumnTransformer setting: columns you don't list are thrown away. *Example:* an accidental `CustomerID` column never reaches the model.

**Residual** — Actual − predicted. *Example:* actual £500, predicted £300 → residual +£200 (under-prediction).

**Ridge regression** — Linear regression with a penalty on large coefficients (L2 regularisation). *Example:* `alpha=0.75`.

**RMSE (root mean squared error)** — Square root of the average squared error, in £. Big errors count much more than in MAE. *Example:* test RMSE £5,007.

**Scaling (StandardScaler)** — Subtract the mean and divide by the standard deviation, so a feature has mean 0 and std 1. *Example:* `recency_days` becomes −2.74 … 1.34.

**Seasonality** — Regular patterns tied to the calendar. *Example:* Sep–Dec spend was 46% higher than Jun–Sep.

**Skewness** — How lopsided a distribution is. Large positive means a long right tail. *Example:* target skewness 22.82 raw, −0.08 after log1p.

**Stratified split** — A split that keeps the share of some group equal in both parts. *Example:* 43.2% zero targets in both train and test.

**Symlog scale** — A plot axis that's linear near 0 and logarithmic further out, so 0 and £100k fit on one chart. *Example:* the scatter plots in step 5.

**Target** — The value we want to predict. *Example:* `target_spend_90d`.

**Test set** — Data held back and used once at the very end, to estimate performance on new data. *Example:* 674 customers.

**Train/test split** — Dividing data into a part to learn from and a part to evaluate on. *Example:* 80/20.

**TransformedTargetRegressor** — A scikit-learn wrapper that trains on a transformed target (like log1p) and converts predictions back. *Example:* predict log1p(spend), then return expm1(prediction) in £.

**Unit test (pytest)** — A small automatic check that code does what it should. *Example:* adding fake future transactions must not change any feature.

**Validation** — Measuring performance on data not used to fit the model, here through CV folds. *Example:* the 5th fold in each CV round.

**Zero-inflated target** — A target with many exact zeros plus a spread of positive values. *Example:* 43% of customers spend £0.

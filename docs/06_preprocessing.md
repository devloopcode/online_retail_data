# Step 6 — Preprocessing pipeline

Notebook: `notebooks/06_preprocessing.ipynb` · Code: `src/retail/pipeline.py`

## What
We built one scikit-learn `ColumnTransformer` that turns the 12 raw features into 16 model-ready numbers:
1. **"was missing" flags**, computed from the original values
2. numeric columns: fill missing with the median → `log1p` → standard scaling
3. `country`: one-hot encoding, with rare countries grouped as "infrequent"

It sits inside a `Pipeline` together with the model. We also prepared a log-target version with `TransformedTargetRegressor`.

## Why
- **Fit on train only.** The fill-in median and the scaling mean/std are *learned from data*. If they're computed on all customers, the test customers influence training.
  - *Tiny example:* the test set contains a £100k customer. Scaling on all data shifts every training customer's scaled value because of that one test customer. The model has "seen" the test set.
  - Inside a `Pipeline`, `fit` only ever sees the rows it's given. In 5-fold CV, each fold re-learns the median and scaling from its own 4/5 of the data.
- **Flags before filling.** After filling, a one-time buyer's gap looks like a normal "46.4 days". The flag keeps the fact "this person bought only once". If we filled first, there would be nothing left to flag.
- **`remainder="drop"` on purpose.** If someone later adds `CustomerID` to X by accident, it's silently dropped instead of becoming a "feature" that the model memorises. The assert on the output width catches the opposite mistake: a column we *wanted* is missing.
- **Column lists from X, not df.** `df` contains the target. Building column lists from `df` could put the target into the features, which is the worst possible leak.

## How
```python
num_cols = X.select_dtypes(include="number").columns.tolist()   # from X, never from df
missing_cols = [c for c in num_cols if X[c].isna().any()]

ColumnTransformer([
    ("was_missing", MissingIndicator(features="all"), missing_cols),   # 1 = value was NaN
    ("num", Pipeline([("impute", SimpleImputer(strategy="median")),   # NaN -> train median
                      ("log1p", FunctionTransformer(safe_log1p)),      # squash long tails
                      ("scale", StandardScaler())]), num_cols),        # mean 0, std 1
    ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                      ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                               min_frequency=20))]), cat_cols),
], remainder="drop")
```
- `MissingIndicator` outputs 1 where the value was missing and 0 otherwise.
- `SimpleImputer(strategy="median")` remembers each column's training median and fills NaNs with it.
- `log1p` makes £100 and £100,000 differ by about 7 units instead of 99,900. That stops a linear model from being dominated by giant customers.
- `StandardScaler` subtracts the training mean and divides by the training std. This matters for Ridge, whose penalty treats all coefficients equally. Trees don't need it, but it doesn't hurt them.
- `OneHotEncoder(min_frequency=20)`: countries with fewer than 20 training customers share one column, `infrequent_sklearn`. An unseen country at prediction time also goes there instead of crashing.

```python
TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=np.expm1)
```
- The model is trained on `log1p(y)`. Predictions are converted back to £ with `expm1` automatically.

## Results (real output)
- Input: 2,693 × 12 → output: **2,693 × 16**. Expected 16 = 1 flag + 11 numeric + 4 country columns. The assert passed.
- Median used to fill `avg_days_between_invoices`: 46.45 days. Flag = 1 for 1,094 of 2,693 training customers.
- Countries with their own column: France, Germany, United Kingdom. 33 countries were grouped as "infrequent".
- After scaling, every numeric column has mean 0.00 and std 1.00 on the training set.
- An unseen country ("Atlantis") was mapped to `infrequent` without error.
- Target skewness: 22.82 → −0.08 with log1p. A "predict the average" model gives £701.68 on the raw target but **£35.71** with a log target.

## What the results mean
- The pipeline is a single object. CV, the final test, the saved model and the Streamlit app all apply the exact same steps.
- **A log target changes what the model aims at.** On log scale, "average" means a *typical* customer (£35.71 here), not the arithmetic mean (£701.68). That usually helps MAE and hurts total-revenue accuracy (it under-predicts big spenders). We'll test both versions in step 7 instead of assuming.

## Interview line
"I put imputation, missing-value flags, log transforms, scaling and one-hot encoding into one ColumnTransformer inside a Pipeline. It's fitted only on training data, uses remainder='drop' on purpose, and I assert the output width so no column sneaks in or out."

## Check yourself
1. Why must the "was missing" flag be computed before imputing?
<details><summary>Answer</summary>After imputing, the NaNs are gone (replaced by the median), so you can no longer tell which rows were missing. The flag keeps that information, here "bought only once".</details>

2. What would go wrong if we scaled the data with <code>StandardScaler().fit(all_customers)</code> before splitting?
<details><summary>Answer</summary>The mean and std would include the test customers, so information about the test set leaks into training. The leak is small but real, and it makes the test score slightly optimistic. Inside a Pipeline, the scaler is fitted only on training rows, including within each CV fold.</details>

3. Why can a log-target model have a better MAE but a worse RMSE?
<details><summary>Answer</summary>On the log scale the model aims at a typical value (close to a median or geometric mean). That reduces absolute errors for the many small customers. But it under-predicts the few huge spenders, and RMSE squares errors, so those big misses dominate it.</details>

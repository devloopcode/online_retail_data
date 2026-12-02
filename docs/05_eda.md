# Step 5 — Exploratory data analysis (training set only)

Notebook: `notebooks/05_eda.ipynb` · Figures: `figures/05_*.png`

## What
We plotted the target and the features for the **2,693 training customers only**, and wrote one plain-language finding under each plot. The test set wasn't opened.

## Why
- EDA shows what the model will face: a spike at zero, a long tail, outliers, missing values. It tells us which transforms make sense.
- *Why training set only:* suppose we notice in the full data that "Other" countries spend a lot, and add a feature for that. If the pattern came mostly from test customers, our test score now rewards a choice that was based on the test set. That's leakage through *our own decisions*.
- *Why units and titles:* "Spend (£)" vs "log(1 + spend)" can look identical on a plot. A reader who doesn't know which scale is used draws the wrong conclusion.

## How
```python
train = pd.read_parquet(TRAIN_FILE)                    # only the train file is opened
skew(y), skew(np.log1p(y))                             # how lopsided the target is
ax.set_xscale("symlog", linthresh=1)                   # log-like axis that still shows 0
train[cols].corr(method="spearman")                    # rank correlation, robust to outliers
savefig(fig, "05_target_distribution.png")             # saves into figures/ at dpi=150
```
- `np.log1p(y)` = log(1 + y). Unlike plain log, it works at 0 (log1p(0) = 0).
- `symlog` scale: linear near zero, logarithmic further out. Plain log can't show 0, and 43% of our targets are 0.
- **Spearman** correlation ranks the customers first, then correlates the ranks. One £100k customer can't dominate it.

## Results and findings (real output)

### 1. Target distribution — `figures/05_target_distribution.png`
- 43.2% zeros. Mean £701.68, median £164.96, max £103,273.99.
- Skewness 22.82 raw → −0.08 after `log1p`. The top 1% of customers hold 31.3% of all target spend.
- **Finding:** almost half the customers spend nothing, and the rest have a long tail. A log target looks much more "normal".
- ⚠️ On the raw plot, one huge customer stretches the axis, and everyone seems to spend ≈ £0.

### 2. Feature boxplots — `figures/05_feature_boxplots.png`
- Max / 99th percentile: `monetary_total` 15.2×, `spend_last_30d` 15.0×, `spend_last_90d` 13.8×, `monetary_avg_invoice` 7.4×, `frequency` 5.7×.
- **Finding:** money and count features are heavily right-skewed. The outliers are real big wholesale customers, so we keep them and use `log1p` in the pipeline.

### 3. Key features vs target — `figures/05_scatter_vs_target.png`
- Share with target = 0 by recency: 26.2% (bought in the last 30 days), 36.6% (30–90), 54.0% (90–180), 63.8% (180+ days).
- **Finding:** past spend goes with future spend, and recent buyers are far more likely to buy again.
- ⚠️ This is association, not cause.

### 4. Correlation heatmap — `figures/05_correlation_heatmap.png`
- Spearman with target: `monetary_total` 0.52, `frequency` 0.49, `n_products` 0.45, `spend_last_90d` 0.43, `recency_days` −0.36.
- Strongest feature pairs: `recency_days`–`spend_last_90d` −0.84, `monetary_avg_invoice`–`avg_basket_items` 0.82, `frequency`–`monetary_total` 0.78.
- **Finding:** the "how much / how often" features carry the most signal, and many features overlap.
- ⚠️ Correlated features will split importance between them (step 9). Correlation ≠ causation.

### 5. Target by country group — `figures/05_target_by_country.png`
| Group | Customers | Mean £ | Median £ | Share zero |
|---|---:|---:|---:|---:|
| United Kingdom | 2,420 | 651.16 | 161.88 | 0.43 |
| Germany | 62 | 858.10 | 404.34 | 0.37 |
| France | 61 | 852.74 | 283.44 | 0.36 |
| Other (33 countries) | 150 | 1,390.68 | 66.68 | 0.49 |
- **Finding:** 90% of customers are UK. Germany and France have higher medians. "Other" has a low median but a high mean, because a few big overseas customers pull it up.
- ⚠️ Groups of ~60 customers are small, so the differences are uncertain.

### 6. Missing values — `figures/05_missing_values.png`
- Only `avg_days_between_invoices` is missing (40.6%), and exactly for the one-time buyers (check printed `True`).
- **Finding:** the missingness *means something* ("bought only once"). We keep that information with a "was missing" flag.

## What the results mean (decisions for the next steps)
1. Try a **log1p target** (step 6), because the raw target is extremely skewed.
2. Apply **log1p to numeric features** before scaling, so Ridge isn't dominated by a few giant customers.
3. Add a **"was missing" flag** for `avg_days_between_invoices`, then fill it with the median.
4. Let the **one-hot encoder group rare countries** (learned on train only).
5. Expect **MAE to be hard to beat**: the median customer spends £164.96 and 43% spend £0.

## Interview line
"EDA on the training set showed 43% zero-spend customers and a skewness of 23, so I tried a log-transformed target. The only missing feature is missing for a reason, one-time buyers, so I kept a 'was missing' flag."

## Check yourself
1. Why use Spearman instead of Pearson correlation here?
<details><summary>Answer</summary>Our money features are very skewed. Pearson is sensitive to a few extreme values, so one £100k customer can create or hide a correlation. Spearman uses ranks, so it measures whether the ordering agrees and isn't dominated by outliers.</details>

2. The "Other" country group has the highest mean spend. Should we conclude overseas customers spend more?
<details><summary>Answer</summary>No. Its median is the lowest (£66.68). A few very large customers pull the mean up. The group is also a mix of 33 countries, and the sample is small. And a correlation like this doesn't tell us about cause.</details>

3. Why not just drop the customers with missing <code>avg_days_between_invoices</code>?
<details><summary>Answer</summary>They are 40.6% of customers, all the one-time buyers. Dropping them would remove a large, important group, and the model would fail on them in real use. The fact that it's missing is itself useful information.</details>

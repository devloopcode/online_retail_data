# Interview Q&A

Likely questions about this project, with answers you can say out loud. Every number is from `reports/metrics.json` or `reports/decision_log.md`.

---

### The problem and the target

**1. Tell me about this project in 30 seconds.**
"I took a year of raw transactions from a UK online gift retailer and predicted how much each existing customer will spend in the next 90 days. The data has no target, so I built one with a time cutoff: features come only from before 11 September 2011, and the target is net spend in the 90 days after. After cleaning, I had 3,367 customers. The best model, gradient boosting trained on absolute error, has a test MAE of £725. That's 26% better than predicting the median, but only 2% better than a naive 'same as last quarter' rule, and I report that honestly."

**2. Why did you need to build a target?**
"The raw data is invoice lines, not customers with labels. I defined the business question, future 90-day spend, and computed it from transactions after a cutoff date. Features come from transactions before it."

**3. How did you choose the cutoff?**
"From the dates only: the end of the data minus 90 days, so the target window is a full 90 days and ends at the last day of data. I never looked at targets to choose it, because choosing a date that makes results look good is a subtle form of overfitting."

**4. What is time leakage, and how did you prevent it?**
"Time leakage is when features use information from the period you're predicting. I filter features with `InvoiceDate < cutoff` (strictly less), and a unit test adds fake transactions on and after the cutoff, including one exactly at it, and checks that no feature changes. Another test rebuilds the real table with all future rows deleted and checks that it matches the saved one."

**5. Why is the target 'net' spend, and why clip it at 0?**
"Net = purchases minus returns, because returns reduce what the retailer actually earns. 30 customers returned more than they bought in the window, which means returns of earlier purchases. Future spend can't be negative, so I clipped those to 0 and logged it."

**6. What about new customers?**
"960 customers first appear after the cutoff, and 34 only had returns before it. They have no purchase history, so the model can't score them. It's for existing customers only, and that's listed as a limitation."

### Data cleaning

**7. What were the main data-quality problems?**
"A quarter of the rows (135,080) had no customer ID, so I dropped them: they can't be attributed. I also removed 40 rows with price ≤ 0, 1,910 fee and adjustment lines like postage and bank charges, two typo orders (74,215 and 80,995 units) that were each cancelled minutes later, and 5,220 exact duplicates. In total I kept 399,655 of 541,909 rows."

**8. Why did you keep cancellations?**
"They're real behaviour. I flagged them as returns, used them to compute net spend, and built a return-rate feature from them. Dropping them would overstate spend. It turned out return rate barely helps the model, but that's a finding, not a reason to have deleted the data."

**9. How did you treat outliers?**
"Most 'outliers' are real wholesale customers, so I kept them and used log transforms to reduce their influence. I removed only two clear data-entry errors: huge orders cancelled in full by the same customer within minutes. I removed both lines of each pair, because dropping just the purchase would leave a fake £168k return."

### Splitting and validation

**10. How did you split the data, and why?**
"One row per customer, then an 80/20 random split with `random_state=42`, stratified on whether the customer spent anything. One row per customer means no customer can be in both train and test. A test asserts that the sets are disjoint."

**11. Why cross-validation instead of one validation set?**
"With about 2,700 customers and a few giant spenders, one validation split is very noisy. The baseline's fold MAE ranged from £448 to £664. Five folds give an average and a spread, so I can tell whether a difference is real."

**12. When did you use the test set?**
"Only after the model was chosen. Reads go through one function that logs every access with its purpose. The test set was used for the final evaluation and for the permutation importance of that same fixed model, never for choosing anything."

### Modelling

**13. Which baselines did you use, and why?**
"Two: predict the training median for everyone, and a naive rule, 'next 90 days = last 90 days'. Baselines make a score meaningful. The naive rule turned out to be very strong: CV MAE £545."

**14. What happened when your models didn't beat the baseline?**
"At first, no tuned model beat the naive rule. I treated that as a possible bug: I checked for leakage, checked the column lists, and broke errors down by customer size. I found that 21 customers with £10k+ caused 24% of the error, that Sep–Dec is peak season (+46% spend), and that my models minimised squared error while I judged them on absolute error. Training gradient boosting with `loss='absolute_error'` fixed the mismatch, with CV MAE £527.77. I made that decision with training CV only and logged it."

**15. Why MAE as the main metric?**
"It's in pounds and easy to explain, and it isn't dominated by a handful of huge customers the way RMSE is. I still report RMSE and R², because they tell a different story: on those, the naive rule wins."

**16. Did you try a log-transformed target? What happened?**
"Yes, with `TransformedTargetRegressor`. It helped Ridge and random forest on MAE, but log models aim at a 'typical' customer, so they under-predict totals badly. The log random forest predicted £679k total against £1.89M actual in CV."

**17. Is your model overfitting?**
"Not much. Train MAE £495 vs CV £528 is a small gap. Test MAE is higher (£725), but the baselines, which can't overfit, jumped by the same amount (£545 → £737). The test set happens to contain more £10k+ customers (11.9 vs 7.8 per 1,000), and 8 of them cause 46% of the test error."

**18. Why not deep learning?**
"It's 3,367 rows of tabular data. Gradient-boosted trees are the standard strong choice there, and they're faster and easier to explain. Deep learning would add complexity without a reason."

### Features and pipeline

**19. What drives the predictions?**
"Past money. Shuffling `monetary_total` raises test MAE by £163, and `spend_last_90d` by £73. Then come recency and frequency at about £22 each. Country, return rate and basket size add essentially nothing."

**20. Why permutation importance rather than built-in tree importance?**
"Permutation importance is measured on unseen data, in my actual metric, and it can show that a feature is useless. Built-in importance is computed on training data and favours continuous features with many split points."

**21. Walk me through your preprocessing.**
"A ColumnTransformer inside a Pipeline. First, missing flags. Then median imputation, log1p and scaling for the numeric columns, and one-hot encoding for country, with rare countries grouped. `remainder='drop'` on purpose, plus an assert that the output has the expected 16 columns. Because it's inside the pipeline, it's re-fitted on each CV fold's training part, so there's no leakage."

**22. Why add a 'was missing' flag?**
"The only missing feature is the average gap between orders, and it's missing exactly for one-time buyers. After imputing the median, that fact would be lost. The flag keeps it."

### Results, limits and next steps

**23. Would you deploy this model?**
"For ranking or segmenting customers, such as who to target, yes, alongside the naive rule. For forecasting total revenue, no: it predicts about half of actual total spend, because it aims at typical customers and doesn't capture seasonality."

**24. Does it hold up over time?**
"I trained the same configuration at an earlier cutoff (13 June) and predicted Sep–Dec. MAE was £523, about the same as in-time CV, and still better than the naive rule. But it forecast only 49% of total spend, because it had never seen a Christmas peak."

**25. What would you do next?**
"A two-part model: first the probability of buying, then the amount if they buy, which fits the 43% zeros. Seasonal features once there's more than one year of data. Quantile regression to give a range instead of one number. And separate handling of the very largest accounts."

**26. What was the hardest part?**
"Designing the target without leakage, and accepting that a naive baseline is hard to beat. The honest conclusion, a small MAE gain and a worse RMSE, is less exciting than a big R², but it's what the data says."

# Step 10 — Save the model and the Streamlit demo

Code: `retail.train.save_model`, `app/streamlit_app.py` · Outputs: `models/spend_model.joblib`, `models/metadata.json`

## What
We saved the **whole fitted pipeline** (preprocessing + model) to one file with `joblib`, plus a `metadata.json` that describes it. We built a small Streamlit app where you type in a customer's history and get a predicted 90-day spend.

## Why
- **Save the pipeline, not just the model.** The model expects scaled, log-transformed, one-hot-encoded inputs. If you only save the regressor, every user has to re-implement the preprocessing exactly. One small difference, like a different median, gives silently wrong predictions. Saving the pipeline means "raw features in, £ out".
- **Metadata** answers "what is this file?" six months later: which model, trained on what cutoff, with which features, which library versions (a model saved with one scikit-learn version may not load in another), and how well it scored.
- **A demo** shows you can turn a notebook into something a non-technical person can use, and it forces you to think about real inputs: what if someone has only one order?

## How
```python
joblib.dump(model, "models/spend_model.joblib")       # the fitted Pipeline, one file
json.dump({"model_name": ..., "cutoff": ..., "features": FEATURES,
           "metrics": {...}, "versions": {"scikit-learn": sklearn.__version__, ...}}, f)
```
- `joblib` is a faster version of Python's `pickle` for objects holding large NumPy arrays.

In the app:
```python
model = joblib.load(MODEL_FILE)                       # cached with @st.cache_resource
X = build_row(...)                                    # form inputs -> the 12 training columns
pred = max(model.predict(X)[0], 0)                    # spend can't be negative
```
- `build_row` applies the **same rules as training**. Average order value = total ÷ orders. Return rate = returned £ ÷ total £. The gap between orders is NaN when there's only one order, so the pipeline's "was missing" flag works as in training.
- The form checks impossible inputs. For example, "last order" can't be earlier than "first order", and 30-day spend can't exceed 90-day spend.
- Predictions are clipped at £0 for display only. The MAE-trained model can dip slightly below 0 (step 8). The reported metrics use the raw predictions.
- The app shows the naive rule's answer next to the model, plus a warning that predictions are median-like and under-predict big spenders.

Run it:
```bash
python -m retail.train            # builds models/spend_model.joblib if missing
streamlit run app/streamlit_app.py
```

## Results (real output)
- `models/spend_model.joblib`: 397,234 bytes. `models/metadata.json` lists the model name, cutoff 2011-09-11, horizon 90 days, the 12 features, best hyperparameters, train/CV/test metrics and versions (Python 3.13.7, scikit-learn 1.9.1, pandas 3.1.2, numpy 2.5.5, joblib 1.6.0).
- Re-running `prepare_data()` from `train.py` reproduced the notebooks' clean, train and test files exactly (`identical: [True, True, True]`).
- App test (Streamlit `AppTest`): no exceptions. Default inputs (4 orders, £1,500 total, £400 in the last 90 days, UK) → predicted **£541** vs naive rule £400. A one-order customer from an "Other" country also works (→ £527).
- `streamlit run app/streamlit_app.py` starts and its health endpoint answers `ok`.

## What the results mean
- Anyone with the repo can rebuild the model (`python -m retail.train`) and get the same file and numbers, because every random seed is fixed.
- The model file only works with the library versions in `requirements.txt`. That's why the versions are pinned and recorded in metadata.
- The demo is honest about its limits: it shows the typical error and the naive alternative.

## Interview line
"I saved the entire sklearn pipeline with joblib plus a metadata file with versions, cutoff, features and metrics. The Streamlit app reuses that exact object, so the preprocessing in the demo is guaranteed to match training."

## Check yourself
1. Why save the full pipeline instead of just the trained regressor?
<details><summary>Answer</summary>The regressor expects preprocessed inputs (imputed, log-transformed, scaled, one-hot). Saving the pipeline keeps the exact learned medians, scaling and categories with the model. Users pass raw features and the preprocessing can't drift.</details>

2. Why record library versions in <code>metadata.json</code>?
<details><summary>Answer</summary>Pickled or joblib'd sklearn objects are tied to the version that created them. Loading with a different version can fail or behave differently. The metadata tells you which environment to recreate.</details>

3. The app sets "average days between orders" to NaN for one-order customers. Why not use the number the user typed?
<details><summary>Answer</summary>In training, that feature was NaN for every one-time buyer, and the model learned from the "was missing" flag. Feeding a made-up gap would create an input the model never saw for such customers. The app must follow the same rules as training.</details>

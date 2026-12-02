# CLAUDE.md — rules for this project

Portfolio project for a beginner aiming at an ML internship. The goal is understanding, not just working code.

## Task
- Data: UCI Online Retail (id 352), loaded with `ucimlrepo` (`retail.data.load_raw`). Never commit data.
- Tabular regression: predict each customer's net spend in the 90 days after a cutoff.
- Cutoff = midnight after the last data day minus 90 days (`retail.config.compute_cutoff`). Never chosen by looking at targets.
- Features use ONLY transactions strictly before the cutoff. Target = net spend in [cutoff, cutoff+90d), clipped at 0, and 0 if no purchase.
- One row per customer with ≥1 purchase before the cutoff. 80/20 customer split, `RANDOM_STATE=42`.

## Rules
- Reusable logic in `src/retail/`; notebooks import it and tell the story (one per step).
- Test set: read only through `retail.features.load_test_set` and only in step 8 (final evaluation). It's logged in `reports/test_set_access.log`.
- Never invent numbers. Every number in docs/README comes from code that was run (`reports/metrics.json`, `reports/decision_log.md`, notebook output).
- Run notebooks with `jupyter nbconvert --to notebook --execute --inplace notebooks/NN_*.ipynb` before writing their docs.
- If R² > 0.9 or results look too good or too bad, suspect leakage and investigate before moving on.
- Every plot: title, axis labels with units (£, days), saved to `figures/` at dpi=150, with one plain-language finding.
- Each step gets `docs/NN_step.md` with: What, Why, How, Results, What the results mean, Interview line, Check yourself (answers in `<details>`). Add new terms to `docs/glossary.md`. Use short sentences and explain any jargon.
- Keep `pytest` passing (leakage + cleaning tests). Commit after each step.

## Commands
```bash
source .venv/bin/activate          # Python 3.11+
pip install -r requirements.txt    # also installs this package in editable mode
python -m retail.train             # full pipeline from raw data to model + metrics
pytest
streamlit run app/streamlit_app.py
```

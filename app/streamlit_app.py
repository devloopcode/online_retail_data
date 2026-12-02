"""Streamlit demo: enter a customer's past behaviour -> predicted spend in the next 90 days.

Run from the project root:
    streamlit run app/streamlit_app.py
The saved pipeline (preprocessing + model) is loaded from models/spend_model.joblib.
Build it first with:  python -m retail.train
"""
import json

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from retail.config import METADATA_FILE, MODEL_FILE
from retail.features import FEATURES

st.set_page_config(page_title="Customer 90-day spend", page_icon="🛍️", layout="centered")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_FILE), json.loads(METADATA_FILE.read_text())


def build_row(country, recency, tenure, n_orders, total_spend, n_products, avg_units,
              avg_gap, returned, spend_30, spend_90) -> pd.DataFrame:
    """Turn the form inputs into exactly the feature columns the model was trained on."""
    row = {
        "recency_days": recency,
        "tenure_days": tenure,
        "frequency": n_orders,
        "monetary_total": total_spend,
        "monetary_avg_invoice": total_spend / n_orders,
        "n_products": n_products,
        "avg_basket_items": avg_units,
        "avg_days_between_invoices": np.nan if n_orders == 1 else avg_gap,  # same rule as training
        "return_rate": returned / total_spend if total_spend > 0 else 0.0,
        "spend_last_30d": spend_30,
        "spend_last_90d": spend_90,
        "country": country,
    }
    return pd.DataFrame([row])[FEATURES]


def main():
    if not MODEL_FILE.exists():
        st.error("No saved model found. Run `python -m retail.train` first.")
        st.stop()
    model, meta = load_model()
    test = meta["metrics"]["test"]

    st.title("Predict a customer's spend in the next 90 days")
    st.caption(
        f"Model: {meta['model_name']} · trained on data before {meta['cutoff']} · "
        f"test MAE £{test['mae']:,.0f} (typical error), R² {test['r2']:.2f}"
    )

    with st.form("customer"):
        st.subheader("Customer history (before today)")
        c1, c2 = st.columns(2)
        country = c1.selectbox("Country", ["United Kingdom", "Germany", "France", "EIRE", "Spain",
                                           "Netherlands", "Belgium", "Other"])
        n_orders = c2.number_input("Number of orders", min_value=1, value=4, step=1)
        recency = c1.number_input("Days since last order", min_value=1.0, value=30.0, step=1.0)
        tenure = c2.number_input("Days since first order", min_value=1.0, value=200.0, step=1.0)
        total_spend = c1.number_input("Total spent so far (£)", min_value=0.01, value=1500.0, step=50.0)
        n_products = c2.number_input("Distinct products bought", min_value=1, value=40, step=1)
        avg_units = c1.number_input("Average units per order", min_value=1.0, value=150.0, step=10.0)
        avg_gap = c2.number_input("Average days between orders", min_value=0.0, value=50.0, step=1.0,
                                  help="Ignored when there is only 1 order (it's undefined).")
        returned = c1.number_input("Total value returned (£)", min_value=0.0, value=0.0, step=10.0)
        spend_90 = c2.number_input("Spent in the last 90 days (£)", min_value=0.0, value=400.0, step=50.0)
        spend_30 = c1.number_input("Spent in the last 30 days (£)", min_value=0.0, value=100.0, step=10.0)
        submitted = st.form_submit_button("Predict")

    problems = []
    if tenure < recency:
        problems.append("'Days since first order' must be ≥ 'Days since last order'.")
    if spend_30 > spend_90:
        problems.append("Spend in the last 30 days can't exceed spend in the last 90 days.")
    if spend_90 > total_spend:
        problems.append("Spend in the last 90 days can't exceed total spend.")
    for p in problems:
        st.warning(p)

    if submitted and not problems:
        X = build_row(country, recency, tenure, n_orders, total_spend, n_products, avg_units,
                      avg_gap, returned, spend_30, spend_90)
        raw_pred = float(model.predict(X)[0])
        pred = max(raw_pred, 0.0)  # spend can't be negative; the MAE-trained model can dip below 0
        m1, m2 = st.columns(2)
        m1.metric("Predicted spend, next 90 days", f"£{pred:,.0f}")
        m2.metric("Naive rule (= last 90 days)", f"£{spend_90:,.0f}")
        st.info(
            "This is a *typical* (median-like) estimate for a customer like this one. "
            f"On held-out customers the average error was about £{test['mae']:,.0f}, and big "
            "spenders are usually under-predicted. Use it to rank customers, not to forecast revenue."
        )
        with st.expander("Features sent to the model"):
            st.dataframe(X.T.rename(columns={0: "value"}).astype(str))


if __name__ == "__main__":
    main()

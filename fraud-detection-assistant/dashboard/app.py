import streamlit as st
import pandas as pd
import joblib
import os

st.set_page_config(page_title="Fraud Detection Assistant", layout="wide")

@st.cache_resource
def load_model():
    return joblib.load(os.path.join('models', 'fraud_model.pkl'))

st.title("🛡️ Fraud Detection Assistant")

model = load_model()

uploaded = st.file_uploader("Upload transactions CSV", type=['csv'])
if uploaded:
    df = pd.read_csv(uploaded)
    X = df.drop(columns=[c for c in ['label','txn_id'] if c in df.columns], errors='ignore')
    prob = model.predict_proba(X)[:,1]
    pred = (prob >= 0.5).astype(int)
    out = df.copy()
    out['fraud_prob'] = prob
    out['fraud_pred'] = pred
    st.dataframe(out.head(50))
    st.download_button("Download Predictions", out.to_csv(index=False), file_name="predictions.csv")

    st.subheader("Review Queue")
    flagged = out[out['fraud_pred']==1].head(200)
    st.dataframe(flagged)
else:
    st.info("Upload a CSV like `data/transactions.csv`.")

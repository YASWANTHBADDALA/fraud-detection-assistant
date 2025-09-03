import os, joblib, shap, pandas as pd, matplotlib.pyplot as plt

def main():
    model = joblib.load(os.path.join('models', 'fraud_model.pkl'))
    df = pd.read_csv(os.path.join('data', 'transactions.csv'))
    X = df.drop(columns=['label', 'txn_id'])
    explainer = shap.Explainer(model.predict_proba, X, algorithm='permutation')
    shap_values = explainer(X)
    shap.plots.beeswarm(shap_values, show=False)
    plt.tight_layout()
    out_path = 'shap_summary.png'
    plt.savefig(out_path, dpi=160)
    print(f"Saved SHAP summary to {out_path}")

if __name__ == "__main__":
    main()

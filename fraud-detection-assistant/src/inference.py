import argparse, os, pandas as pd, joblib

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', required=True, help='Input CSV with transactions')
    ap.add_argument('--output', default='predictions.csv', help='Output CSV path')
    return ap.parse_args()

def main():
    args = parse_args()
    model = joblib.load(os.path.join('models', 'fraud_model.pkl'))
    df = pd.read_csv(args.input)
    if 'label' in df.columns:
        X = df.drop(columns=['label', 'txn_id'])
    else:
        X = df.drop(columns=['txn_id'])
    probs = model.predict_proba(X)[:,1]
    preds = (probs >= 0.5).astype(int)
    out = df.copy()
    out['fraud_prob'] = probs
    out['fraud_pred'] = preds
    out.to_csv(args.output, index=False)
    print(f"Saved predictions to {args.output}")

if __name__ == "__main__":
    main()

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, precision_score
import joblib
import os

DATA_PATH = os.path.join('data', 'transactions.csv')
MODEL_DIR = 'models'
os.makedirs(MODEL_DIR, exist_ok=True)

def load_data(path):
    df = pd.read_csv(path)
    return df

def build_pipeline(cat_features, num_features):
    pre = ColumnTransformer([
        ('cat', OneHotEncoder(handle_unknown='ignore'), cat_features),
        ('num', 'passthrough', num_features)
    ])
    clf = RandomForestClassifier(n_estimators=300, max_depth=12, random_state=42, n_jobs=-1)
    pipe = Pipeline([('pre', pre), ('clf', clf)])
    return pipe

def main():
    df = load_data(DATA_PATH)
    y = df['label']
    X = df.drop(columns=['label', 'txn_id'])

    cat_features = ['merchant', 'city']
    num_features = [c for c in X.columns if c not in cat_features]

    pipe = build_pipeline(cat_features, num_features)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
    pipe.fit(X_train, y_train)

    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test)[:,1]
    prec = precision_score(y_test, y_pred, zero_division=0)

    print(classification_report(y_test, y_pred))
    print(f"Precision: {prec:.3f}")

    joblib.dump(pipe, os.path.join(MODEL_DIR, 'fraud_model.pkl'))
    joblib.dump({'cat_features': cat_features, 'num_features': num_features}, os.path.join(MODEL_DIR, 'meta.pkl'))
    print("Saved model to models/fraud_model.pkl")

if __name__ == "__main__":
    main()

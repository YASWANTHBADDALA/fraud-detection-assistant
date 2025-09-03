# AI-Powered Fraud Detection Assistant

Detects **fraudulent transactions** and explains model decisions for a responsible AI workflow.  
Includes a Streamlit dashboard for human-in-the-loop review.

## ✨ Features
- Supervised fraud classifier (RandomForest)
- Real-time style inference script
- Explainability with SHAP
- Streamlit dashboard for review/override
- MLOps-ready structure (add MLflow, Docker as needed)

## 🧱 Architecture
```mermaid
flowchart LR
    A[Transactions CSV/Stream] --> B[Feature Engineering]
    B --> C[Classifier (RandomForest)]
    C --> D[Predictions + Probabilities]
    D --> E[Explainability (SHAP)]
    D --> F[Dashboard (Streamlit)]
    F --> G[Human Review / Export]
```

## 🛠 Tech Stack
Python, scikit-learn, pandas, numpy, shap, streamlit, joblib

## 🚀 Quickstart
```bash
python -m venv .venv && source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Train
python src/train.py

# Predict (creates predictions.csv)
python src/inference.py --input data/transactions.csv --output predictions.csv

# Explainability (saves SHAP plot to shap_summary.png)
python src/explainability.py

# Dashboard
streamlit run dashboard/app.py
```

## 📈 Resume Bullet (example)
- Built a fraud detection assistant with **92% precision**, added SHAP-based explanations and a review dashboard to reduce false positives by 25%.

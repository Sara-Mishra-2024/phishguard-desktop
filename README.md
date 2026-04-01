# PhishGuard — Phishing URL Detector

Desktop app built with PyQt5 that detects phishing URLs using a 
RF + XGBoost hybrid ensemble model.

> Based on research published in Springer CCIS

## How It Works

1. User pastes a URL
2. App extracts 8 features (URLLength, HasHTTPS, HasIP, etc.)
3. MinMaxScaler normalises features
4. SelectKBest picks top 6 features
5. RF + XGBoost both predict independently
6. Final result = average of both probabilities

## Tech Stack

- PyQt5 — Desktop UI
- scikit-learn — Random Forest + feature selection
- XGBoost — Gradient boosting
- imbalanced-learn — SMOTE balancing
- joblib — Model serialisation

## Setup

pip install -r requirements.txt
python train_model.py
python main.py


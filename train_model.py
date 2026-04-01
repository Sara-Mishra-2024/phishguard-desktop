"""
Exact replication of Phishing_SRM__2_.ipynb

Cell 2  -> load both CSV datasets
Cell 3  -> map labels (phishing=1, legitimate=0)
Cell 5  -> merge datasets
Cell 7  -> drop duplicates and nulls
Cell 8  -> extract 8 URL features
Cell 12 -> MinMaxScaler
Cell 13 -> SMOTE(random_state=42)
Cell 14 -> SelectKBest(mutual_info_classif, k=6)
Cell 16 -> train_test_split(test_size=0.2, stratify)
Cell 17 -> RandomForestClassifier(n_estimators=300, max_depth=20)
Cell 18 -> XGBClassifier(n_estimators=400, learning_rate=0.05)
Cell 19 -> final_prob = (rf_prob + xgb_prob) / 2
"""

import os
import re
import joblib
import pandas as pd
import numpy as np
from urllib.parse import urlparse
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score,
    recall_score, f1_score, roc_auc_score
)
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

os.makedirs("models", exist_ok=True)


# ── Cell 8: exact function from your notebook ─────────────────────────────────
def extract_url_features(url):
    return {
        "URLLength":    len(url),
        "DomainLength": len(urlparse(url).netloc),
        "HasAtSymbol":  1 if "@" in url else 0,
        "HasHyphen":    1 if "-" in url else 0,
        "HasHTTPS":     1 if url.startswith("https") else 0,
        "NumDots":      url.count("."),
        "NumSlashes":   url.count("/"),
        "HasIP":        1 if re.search(r"\d+\.\d+\.\d+\.\d+", url) else 0
    }


# ── Cell 2: Load both datasets ────────────────────────────────────────────────
print("Loading datasets...")
df1 = pd.read_csv("dataset_phishing (1).csv")
df2 = pd.read_csv("PhiUSIIL_Phishing_URL_Dataset.csv")

df1["Label"] = df1["status"].map({"phishing": 1, "legitimate": 0})

# Print raw values first so we know what we are working with
print("df2 label unique values:", df2["label"].unique())
print("df2 label value counts:", df2["label"].value_counts().to_dict())

# Keep df2 labels as-is for now — we will verify from sanity check output
df2["Label"] = df2["label"]

# ── Cell 4: Standardise URL column name ──────────────────────────────────────
df1 = df1.rename(columns={"url": "URL"})

# ── Cell 5: Merge both datasets ───────────────────────────────────────────────
df = pd.concat(
    [df1[["URL", "Label"]], df2[["URL", "Label"]]],
    ignore_index=True
)
print(f"Merged shape: {df.shape}")
print(df["Label"].value_counts())

# Sanity check: print 3 known phishing URLs and their labels
print("\nSample phishing URLs (should all show Label=1):")
print(df[df["URL"].str.contains("paypa1|xyz|secure-login", na=False)][["URL","Label"]].head(3))

# Sanity check: print 3 known legit URLs and their labels
print("\nSample legit URLs (should all show Label=0):")
print(df[df["URL"].str.contains("google|github|wikipedia", na=False)][["URL","Label"]].head(3))

# ── Cell 7: Remove duplicates and nulls ───────────────────────────────────────
df.drop_duplicates(inplace=True)
df.dropna(inplace=True)
print(f"After cleaning: {df.shape}")

# ── Cell 8: Extract URL features ─────────────────────────────────────────────
print("Extracting URL features...")
url_features = df["URL"].apply(lambda x: pd.Series(extract_url_features(x)))
df = pd.concat([df, url_features], axis=1)

# ── Cell 10: Split X and y ───────────────────────────────────────────────────
X = df.drop(columns=["URL", "Label"])
y = df["Label"]
feature_names = list(X.columns)
print(f"Features: {feature_names}")

# ── Cell 12: MinMaxScaler ────────────────────────────────────────────────────
scaler   = MinMaxScaler()
X_scaled = scaler.fit_transform(X)
X_scaled = pd.DataFrame(X_scaled, columns=X.columns)

# ── Cell 13: SMOTE to balance classes ────────────────────────────────────────
print("Applying SMOTE...")
smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X_scaled, y)
print(f"After SMOTE: {y_resampled.value_counts().to_dict()}")

# ── Cell 14: SelectKBest top 6 features ──────────────────────────────────────
selector   = SelectKBest(mutual_info_classif, k=6)
X_selected = selector.fit_transform(X_resampled, y_resampled)
selected_features = X_scaled.columns[selector.get_support()].tolist()
print(f"Selected features: {selected_features}")

# ── Cell 16: Train / test split ──────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X_selected, y_resampled,
    test_size=0.2,
    random_state=42,
    stratify=y_resampled
)
print(f"Train: {X_train.shape[0]}   Test: {X_test.shape[0]}")

# ── Cell 17: Random Forest ───────────────────────────────────────────────────
print("\nTraining Random Forest...")
rf = RandomForestClassifier(
    n_estimators=300,
    max_depth=20,
    min_samples_split=5,
    min_samples_leaf=2,
    class_weight="balanced",
    random_state=42
)
rf.fit(X_train, y_train)
rf_prob = rf.predict_proba(X_test)[:, 1]
print(f"RandomForest Accuracy: {accuracy_score(y_test, (rf_prob > 0.5).astype(int)):.4f}")

# ── Cell 18: XGBoost ─────────────────────────────────────────────────────────
print("Training XGBoost...")
xgb = XGBClassifier(
    n_estimators=400,
    learning_rate=0.05,
    max_depth=8,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric="logloss",
    random_state=42,
    verbosity=0
)
xgb.fit(X_train, y_train)
xgb_prob = xgb.predict_proba(X_test)[:, 1]
print(f"XGBoost Accuracy: {accuracy_score(y_test, (xgb_prob > 0.5).astype(int)):.4f}")

# ── Cell 19: Ensemble = average probabilities ────────────────────────────────
final_prob = (rf_prob + xgb_prob) / 2
final_pred = (final_prob > 0.5).astype(int)

# ── Cell 20: Final metrics ────────────────────────────────────────────────────
print("\n=== Hybrid Ensemble Results ===")
print(f"Accuracy  : {accuracy_score(y_test, final_pred):.4f}")
print(f"Precision : {precision_score(y_test, final_pred):.4f}")
print(f"Recall    : {recall_score(y_test, final_pred):.4f}")
print(f"F1 Score  : {f1_score(y_test, final_pred):.4f}")
print(f"ROC-AUC   : {roc_auc_score(y_test, final_prob):.4f}")

# ── Save all artifacts ────────────────────────────────────────────────────────
joblib.dump(rf,               "models/rf_model.pkl")
joblib.dump(xgb,              "models/xgb_model.pkl")
joblib.dump(scaler,           "models/scaler.pkl")
joblib.dump(selector,         "models/selector.pkl")
joblib.dump(feature_names,    "models/feature_names.pkl")
joblib.dump(selected_features,"models/selected_features.pkl")

print("\nSaved all models to models/ folder")
print("Now run:  python main.py")
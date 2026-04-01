import os
import re
import joblib
import numpy as np
import pandas as pd
from urllib.parse import urlparse


# ── Exact Cell 8 from your notebook ──────────────────────────────────────────
def extract_url_features(url: str) -> dict:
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


# ── Flags shown in the UI table ───────────────────────────────────────────────
def build_flags(feat: dict) -> list:
    flags = []
    if feat["HasIP"]:
        flags.append(("IP address in URL",  "bad",  "Yes"))
    if feat["HasAtSymbol"]:
        flags.append(("@ symbol found",     "bad",  "Yes"))
    if not feat["HasHTTPS"]:
        flags.append(("HTTPS",              "bad",  "No"))
    else:
        flags.append(("HTTPS",              "good", "Yes"))
    if feat["URLLength"] > 75:
        flags.append(("Long URL",           "bad",  str(feat["URLLength"]) + " chars"))
    if feat["HasHyphen"]:
        flags.append(("Hyphen in URL",      "bad",  "Yes"))
    if feat["NumDots"] > 4:
        flags.append(("Many dots",          "bad",  str(feat["NumDots"])))
    if feat["DomainLength"] > 30:
        flags.append(("Long domain",        "bad",  str(feat["DomainLength"]) + " chars"))
    if feat["NumSlashes"] > 6:
        flags.append(("Deep path",          "bad",  str(feat["NumSlashes"]) + " slashes"))
    return flags


# ── Predictor class ───────────────────────────────────────────────────────────
class PhishingPredictor:

    def __init__(self, model_dir="models"):
        # Check all saved files exist before loading
        files = {
            "rf":       os.path.join(model_dir, "rf_model.pkl"),
            "xgb":      os.path.join(model_dir, "xgb_model.pkl"),
            "scaler":   os.path.join(model_dir, "scaler.pkl"),
            "selector": os.path.join(model_dir, "selector.pkl"),
            "features": os.path.join(model_dir, "feature_names.pkl"),
            "selected": os.path.join(model_dir, "selected_features.pkl"),
        }
        for name, path in files.items():
            if not os.path.exists(path):
                raise FileNotFoundError(
                    f"Missing: {path}\nRun:  python train_model.py"
                )

        # Load everything from disk
        self.rf                = joblib.load(files["rf"])
        self.xgb               = joblib.load(files["xgb"])
        self.scaler            = joblib.load(files["scaler"])
        self.selector          = joblib.load(files["selector"])
        self.feature_names     = joblib.load(files["features"])
        self.selected_features = joblib.load(files["selected"])

    def predict(self, url: str) -> dict:
        url = url.strip()
        if not url:
            raise ValueError("URL cannot be empty.")
        if not url.startswith(("http://", "https://")):
            url = "http://" + url

        # Step 1 — Cell 8: extract 8 raw features
        feat_dict = extract_url_features(url)
        X_raw = pd.DataFrame([feat_dict], columns=self.feature_names)

        # Step 2 — Cell 12: MinMaxScaler (same scaler fitted on training data)
        X_scaled = self.scaler.transform(X_raw)
        X_scaled = pd.DataFrame(X_scaled, columns=self.feature_names)

        # Step 3 — Cell 14: SelectKBest picks top 6 features
        X_selected = self.selector.transform(X_scaled)

        # Step 4 — Cells 17 & 18: get probability from both models
        rf_prob  = self.rf.predict_proba(X_selected)[0][1]
        xgb_prob = self.xgb.predict_proba(X_selected)[0][1]

        # Step 5 — Cell 19: ensemble = simple average
        final_prob  = (rf_prob + xgb_prob) / 2
        is_phishing = bool(final_prob > 0.5)

        # Confidence = how far from 0.5 the ensemble is
        confidence = final_prob * 100 if is_phishing else (1 - final_prob) * 100

        return {
            "url":               url,
            "is_phishing":       is_phishing,
            "confidence":        round(confidence, 1),
            "rf_prob":           round(rf_prob * 100, 1),
            "xgb_prob":          round(xgb_prob * 100, 1),
            "final_prob":        round(final_prob * 100, 1),
            "flags":             build_flags(feat_dict),
            "raw_features":      feat_dict,
            "selected_features": self.selected_features,
        }
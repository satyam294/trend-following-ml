# src/train_model.py
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from utils import scale_features, save_model
from config import PROCESSED_DATA_PATH, STOCK_TICKER, MODEL_PATH

def train_models():
    print("\n🤖 Starting model training...\n")
    
    # Load CSV with Date as index
    df = pd.read_csv(f"{PROCESSED_DATA_PATH}{STOCK_TICKER}_final_dataset.csv", 
                     index_col='Date', parse_dates=True)

    # Features & target
    X = df.drop(columns=["Target", "Close"])
    y = df["Target"]

    # Time-based split (70/30)
    split_idx = int(len(df) * 0.7)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    print(f"📊 Training set size: {len(X_train)}")
    print(f"📊 Test set size: {len(X_test)}\n")

    # Scaling (for models that need it)
    X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)
    save_model(scaler, MODEL_PATH + "scaler.pkl")
    print("✔ Scaler saved\n")

    # Dictionary to store models
    models = {}

    # 1. Logistic Regression (needs scaling)
    print("Training Logistic Regression...")
    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr.fit(X_train_scaled, y_train)
    save_model(lr, MODEL_PATH + "logistic_regression.pkl")
    models['Logistic Regression'] = lr
    print("✔ Logistic Regression trained\n")

    
    # 3. Random Forest (no scaling needed)
    print("Training Random Forest...")
    rf = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        min_samples_split=5,
        random_state=42,
        n_jobs=-1
    )
    rf.fit(X_train, y_train)
    save_model(rf, MODEL_PATH + "random_forest.pkl")
    models['Random Forest'] = rf
    print("✔ Random Forest trained\n")

   
    print("=" * 50)
    print("✅ All models trained and saved successfully!")
    print("=" * 50)
    
    return models

if __name__ == "__main__":
    train_models()
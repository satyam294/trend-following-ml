# src/evaluate_model.py
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pickle
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from utils import scale_features
from config import PROCESSED_DATA_PATH, STOCK_TICKER, MODEL_PATH

def evaluate():
    print("\n📊 Evaluating all models...\n")
    
    # Load CSV with Date as index
    df = pd.read_csv(f"{PROCESSED_DATA_PATH}{STOCK_TICKER}_final_dataset.csv", 
                     index_col='Date', parse_dates=True)

    X = df.drop(columns=["Target", "Close"])
    y = df["Target"]

    # Time-based split
    split_idx = int(len(df) * 0.7)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    # Load scaler and scale features
    scaler = pickle.load(open(MODEL_PATH + "scaler.pkl", "rb"))
    X_train_scaled = scaler.transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Models to evaluate: (name, filename, needs_scaling)
    model_configs = [
        ("Logistic Regression", "logistic_regression.pkl", True),
        ("Random Forest", "random_forest.pkl", False)
    ]

    results = []

    for model_name, filename, needs_scaling in model_configs:
        print("=" * 60)
        print(f"🔍 Evaluating: {model_name}")
        print("=" * 60)
        
        # Load model
        model = pickle.load(open(MODEL_PATH + filename, "rb"))
        
        # Make predictions
        if needs_scaling:
            y_pred = model.predict(X_test_scaled)
        else:
            y_pred = model.predict(X_test)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        cm = confusion_matrix(y_test, y_pred)
        
        # Store results
        results.append({
            'Model': model_name,
            'Accuracy': accuracy,
            'Precision': precision,
            'Recall': recall,
            'F1 Score': f1
        })
        
        # Print results
        print(f"  Accuracy:  {accuracy:.4f}")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall:    {recall:.4f}")
        print(f"  F1 Score:  {f1:.4f}")
        print(f"  Confusion Matrix:")
        print(f"    {cm[0]}")
        print(f"    {cm[1]}")
        print()

    # Summary comparison
    print("\n" + "=" * 60)
    print("📈 MODEL COMPARISON SUMMARY")
    print("=" * 60)
    
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values('F1 Score', ascending=False)
    
    print(results_df.to_string(index=False))
    print("\n🏆 Best Model (by F1 Score): " + results_df.iloc[0]['Model'])
    print("=" * 60)
    
    return results_df

if __name__ == "__main__":
    evaluate()
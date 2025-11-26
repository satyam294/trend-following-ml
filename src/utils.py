# src/utils.py

import pandas as pd
from sklearn.preprocessing import StandardScaler
import pickle

def scale_features(X_train, X_test):
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled, scaler

def save_model(model, path):
    with open(path, "wb") as f:
        pickle.dump(model, f)

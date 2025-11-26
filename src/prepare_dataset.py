# src/prepare_dataset.py

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
from config import STOCK_TICKER, PROCESSED_DATA_PATH

def prepare_dataset():
    print("\n📦 Preparing final ML dataset...")

    input_path = os.path.join(PROCESSED_DATA_PATH, f"{STOCK_TICKER}_with_indicators.csv")
    df = pd.read_csv(input_path, index_col="Date", parse_dates=True)

    # Create the target column
    df["Target"] = (df["Close"].shift(-1) > df["Close"]).astype(int)

    # Remove last row (no future value)
    df.dropna(inplace=True)

    output_path = os.path.join(PROCESSED_DATA_PATH, f"{STOCK_TICKER}_final_dataset.csv")
    df.to_csv(output_path)

    print(f"✔ Dataset prepared and saved to: {output_path}\n")

    return df

if __name__ == "__main__":
    prepare_dataset()

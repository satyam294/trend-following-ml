# src/fetch_data.py

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import yfinance as yf
import pandas as pd
from config import STOCK_TICKER, START_DATE, END_DATE, RAW_DATA_PATH

def fetch_price_data():
    print(f"\n📥 Downloading data for: {STOCK_TICKER}")

    # Download from yfinance
    df = yf.download(STOCK_TICKER, start=START_DATE, end=END_DATE)

    # Check if data is empty
    if df.empty:
        print("❌ ERROR: No data downloaded. Check ticker or internet connection.")
        return

    print(f"✔ Downloaded {len(df)} rows")

    # FIX: Flatten MultiIndex columns if they exist
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    # Ensure index has a name
    df.index.name = "Date"

    # Ensure the raw folder exists
    os.makedirs(RAW_DATA_PATH, exist_ok=True)

    # Full path of the CSV
    save_path = os.path.join(RAW_DATA_PATH, f"{STOCK_TICKER}_price.csv")

    # If an old corrupted file exists, delete it
    if os.path.exists(save_path):
        os.remove(save_path)

    # Save file properly
    df.to_csv(save_path, index=True)

    print(f"✔ Saved cleaned CSV to: {save_path}\n")


if __name__ == "__main__":
    fetch_price_data()
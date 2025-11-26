# src/compute_indicators.py
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import ta            # technical analysis library (pip install ta)
from config import RAW_DATA_PATH, STOCK_TICKER, PROCESSED_DATA_PATH

def compute_indicators():
    df = pd.read_csv(f"{RAW_DATA_PATH}{STOCK_TICKER}_price.csv", parse_dates=True, index_col="Date")

    # Trend Indicators
    df["SMA_5"] = df["Close"].rolling(5).mean()
    df["SMA_10"] = df["Close"].rolling(10).mean()
    df["SMA_20"] = df["Close"].rolling(20).mean()
    df["SMA_gap"] = df["SMA_5"] - df["SMA_20"]

    # Momentum Indicators
    df["ROC"] = df["Close"].pct_change(3)
    df["MACD"] = ta.trend.macd(df["Close"])
    df["MACD_signal"] = ta.trend.macd_signal(df["Close"])

    # RSI
    df["RSI_14"] = ta.momentum.rsi(df["Close"], window=14)

    # Volatility
    df["Volatility_5"] = df["Close"].pct_change().rolling(5).std()

    # Volume Indicators
    df["Volume_Change"] = df["Volume"].pct_change()
    df["Volume_MA_5"] = df["Volume"].rolling(5).mean()

    df.to_csv(f"{PROCESSED_DATA_PATH}{STOCK_TICKER}_with_indicators.csv")
    print("Indicators computed and saved.")
    return df

if __name__ == "__main__":
    compute_indicators()

# src/eda.py

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from config import STOCK_TICKER, PROCESSED_DATA_PATH

def run_eda():

    print("\n📊 Running Exploratory Data Analysis (EDA)...\n")

    # Load processed indicator dataset
    df_path = os.path.join(PROCESSED_DATA_PATH, f"{STOCK_TICKER}_with_indicators.csv")
    df = pd.read_csv(df_path, index_col="Date", parse_dates=True)

    # Create output folder for plots
    save_dir = "reports"
    os.makedirs(save_dir, exist_ok=True)

    # ------------------------------
    # A. NUMERICAL EDA
    # ------------------------------

    print("➤ Dataset Shape:", df.shape)
    print("\n➤ Available Columns:", df.columns.tolist())
    print("\n➤ Descriptive Statistics:\n", df.describe())

    print("\n➤ Skewness:\n", df.skew(numeric_only=True))
    print("\n➤ Kurtosis:\n", df.kurtosis(numeric_only=True))

    print("\n➤ Percentiles (5%, 25%, 50%, 75%, 95%):\n",
          df.quantile([0.05, 0.25, 0.50, 0.75, 0.95]))

    # ------------------------------
    # B. VISUAL EDA
    # ------------------------------

    # 1. Histogram of Close Price
    if "Close" in df.columns:
        plt.figure(figsize=(8,5))
        sns.histplot(df["Close"], kde=True, bins=40)
        plt.title("Distribution of Close Price")
        plt.savefig(f"{save_dir}/hist_close.png")
        plt.close()
        print("✔ Saved: hist_close.png")

    # 2. Boxplot of Volatility (check if it exists)
    if "Volatility" in df.columns:
        plt.figure(figsize=(8,5))
        sns.boxplot(x=df["Volatility"])
        plt.title("Boxplot of Volatility")
        plt.savefig(f"{save_dir}/box_volatility.png")
        plt.close()
        print("✔ Saved: box_volatility.png")
    else:
        print("⚠ Skipping Volatility boxplot (column not found)")

    # 3. Scatter plot of SMA vs Close (check if SMA_20 exists)
    if "SMA_20" in df.columns and "Close" in df.columns:
        plt.figure(figsize=(7,5))
        sns.scatterplot(x=df["SMA_20"], y=df["Close"], alpha=0.5)
        plt.title("Scatter: SMA_20 vs Close")
        plt.savefig(f"{save_dir}/scatter_sma20_close.png")
        plt.close()
        print("✔ Saved: scatter_sma20_close.png")
    else:
        print("⚠ Skipping SMA_20 scatter plot (column not found)")

    # 4. Correlation Heatmap
    plt.figure(figsize=(12,9))
    # Only use numeric columns
    numeric_df = df.select_dtypes(include=[np.number])
    corr = numeric_df.corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", square=True, 
                linewidths=0.5, cbar_kws={"shrink": 0.8})
    plt.title("Correlation Heatmap of Features", fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f"{save_dir}/heatmap_correlation.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("✔ Saved: heatmap_correlation.png")

    # 5. Price over time (if Close exists)
    if "Close" in df.columns:
        plt.figure(figsize=(12,6))
        plt.plot(df.index, df["Close"], linewidth=1.5, color='blue', alpha=0.7)
        plt.title(f'{STOCK_TICKER} - Closing Price Over Time', fontsize=14, fontweight='bold')
        plt.xlabel('Date', fontsize=12)
        plt.ylabel('Price ($)', fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(f"{save_dir}/price_over_time.png", dpi=300, bbox_inches='tight')
        plt.close()
        print("✔ Saved: price_over_time.png")

    print(f"\n📁 EDA Visualizations saved to: {save_dir}")
    print("\n✅ EDA Completed.\n")

if __name__ == "__main__":
    run_eda()
# train_predictor.py

import pandas as pd
import numpy as np
import joblib
import os
import lightgbm as lgb
from tqdm import tqdm
import yfinance as yf
from datetime import datetime, timedelta
# os.chdir('/home/neo/Downloads/CODE_Other_Models/Financial_ADK/financial_rag_project')
# --- Configuration ---
PRICES_DIR = "./data"
MODEL_DIR = "./models" # Matching your project structure
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(PRICES_DIR, exist_ok=True)

# --- Tickers to Train Models For ---
TICKERS = ["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA"]  # Add more tickers as needed
LOOKBACK_DAYS = 365 * 5 # Fetch 1 year of historical data

# --- Feature Engineering Parameters ---
WINDOW_SIZE = 10         # How many past days of data to use as features
PREDICTION_HORIZON = 1   # How many days into the future to predict (1 = next day) - default value

def create_features(df, prediction_horizon: int = PREDICTION_HORIZON):
    """Creates time-series features from a stock price DataFrame."""
    # Create a new DataFrame for features to avoid modifying the original
    featured_df = df[['Open', 'High', 'Low', 'Close', 'Volume']].copy()

    # 1. Lag Features (autoregressive part)
    # Use the previous 'WINDOW_SIZE' days' prices as features for each price column
    for col in ['Open', 'High', 'Low', 'Close']:
        for i in range(1, WINDOW_SIZE + 1):
            featured_df[f'{col}_lag_{i}'] = featured_df[col].shift(i)

    # 2. Rolling Window Features
    # Create rolling averages to capture recent trends for each price column
    for col in ['Open', 'High', 'Low', 'Close']:
        featured_df[f'{col}_MA_5'] = featured_df[col].rolling(window=5).mean()
        featured_df[f'{col}_MA_20'] = featured_df[col].rolling(window=20).mean()

    # 3. Volume-based Features
    featured_df['Volume_lag_1'] = featured_df['Volume'].shift(1)
    featured_df['Volume_MA_5'] = featured_df['Volume'].rolling(window=5).mean()

    # 4. Create the target variable
    # The 'target' is the closing price 'prediction_horizon' days in the future
    featured_df['target'] = featured_df['Close'].shift(-prediction_horizon)

    # Drop rows with NaN values created by shifts and rolling windows
    featured_df.dropna(inplace=True)

    return featured_df

def train_single_ticker(ticker: str, lookback_days: int = 365, horizon: int = PREDICTION_HORIZON) -> bool:
    """
    Train a model for a single ticker.
    
    Args:
        ticker: The stock ticker symbol (e.g., 'AAPL')
        lookback_days: Number of days of historical data to fetch
        horizon: Number of days into the future to predict
        
    Returns:
        bool: True if training was successful, False otherwise
    """
    print(f"Training model for {ticker}...")
    
    # Calculate date range
    end_date = datetime.now()
    start_date = end_date - timedelta(days=lookback_days)
    
    try:
        # Download historical data from Yahoo Finance
        df = yf.download(ticker, start=start_date, end=end_date, progress=False)
        
        if df.empty:
            print(f"Skipping {ticker}: No data available from Yahoo Finance.")
            return False
        
        # Ensure proper datetime index
        if not isinstance(df.index, pd.DatetimeIndex):
            df['Date'] = pd.to_datetime(df['Date'])
            df.set_index('Date', inplace=True)
        
        df.sort_index(inplace=True)
        
    except Exception as e:
        print(f"Error downloading data for {ticker}: {e}")
        return False

    # Create features
    data = create_features(df, prediction_horizon=horizon)

    if data.empty:
        print(f"Skipping {ticker}: Not enough data to create features.")
        return False

    # Define features (X) and target (y)
    X = data.drop(columns=['target', 'Open', 'High', 'Low', 'Close', 'Volume'])
    y = data['target']

    # Train the model
    print(f"Training model for {ticker} with {len(X.columns)} features...")

    model = lgb.LGBMRegressor(
        random_state=42,
        n_estimators=200,      # More estimators for better performance
        learning_rate=0.05,
        num_leaves=31
    )
    model.fit(X, y)

    # Save the trained model and the list of features it expects
    joblib.dump(model, os.path.join(MODEL_DIR, f"{ticker}_price_regressor_h{horizon}.joblib"))
    joblib.dump(X.columns.tolist(), os.path.join(MODEL_DIR, f"{ticker}_features_h{horizon}.joblib"))

    print(f"✓ Model for {ticker} saved.")
    return True
    # Download data from Yahoo Finance for each ticker
    for ticker in tqdm(TICKERS, desc="Training Models for each stock"):
        print(f"\nDownloading data for {ticker}...")
        
        # Calculate date range
        end_date = datetime.now()
        start_date = end_date - timedelta(days=LOOKBACK_DAYS)
        
        try:
            # Download historical data from Yahoo Finance
            df = yf.download(ticker, start=start_date, end=end_date, progress=False)
            
            if df.empty:
                print(f"Skipping {ticker}: No data available from Yahoo Finance.")
                continue
            
            # Ensure index is datetime
            if not isinstance(df.index, pd.DatetimeIndex):
                df['Date'] = pd.to_datetime(df['Date'])
                df.set_index('Date', inplace=True)
            
            df.sort_index(inplace=True)
            
        except Exception as e:
            print(f"Error downloading data for {ticker}: {e}")
            continue

        # Create features
        data = create_features(df)

        if data.empty:
            print(f"Skipping {ticker}: Not enough data to create features.")
            continue

        # Define features (X) and target (y)
        X = data.drop(columns=['target', 'Open', 'High', 'Low', 'Close', 'Volume'])
        y = data['target']

        # Train the model
        # We train on the entire history to make the best possible prediction for tomorrow
        print(f"\nTraining model for {ticker} with {len(X.columns)} features...")

        model = lgb.LGBMRegressor(
            random_state=42,
            n_estimators=200,      # More estimators for better performance
            learning_rate=0.05,
            num_leaves=31
        )
        model.fit(X, y)

        # Save the trained model and the list of features it expects
        joblib.dump(model, os.path.join(MODEL_DIR, f"{ticker}_price_regressor.joblib"))
        joblib.dump(X.columns.tolist(), os.path.join(MODEL_DIR, f"{ticker}_features.joblib"))

        print(f"✓ Model for {ticker} saved.")

    print("\nTraining complete! All models saved.")
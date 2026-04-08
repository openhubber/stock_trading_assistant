# app/models/predict.py

import pandas as pd
import numpy as np
import joblib
import os
import yfinance as yf
from pathlib import Path
from datetime import datetime, timedelta

# Import the training function
from .train import train_single_ticker

# --- Configuration ---
MODEL_DIR = Path(__file__).resolve().parent / "models"
PRICES_DIR = Path(__file__).resolve().parent / "data"

def predict_stock_price(ticker: str = 'AAPL', horizon: int = 1) -> dict:
    """
    Predicts the future closing price for a given stock ticker.

    Args:
        ticker: The stock ticker (e.g., 'AAPL'). Defaults to 'AAPL'.
        horizon: Number of days into the future to predict. Defaults to 1.

    Returns:
        A dictionary with the predicted price or an error message.
    """
    try:
        # Load the trained model and its required features
        model = joblib.load(MODEL_DIR / f"{ticker}_price_regressor_h{horizon}.joblib")
        features_list = joblib.load(MODEL_DIR / f"{ticker}_features_h{horizon}.joblib")

        # Download the latest historical data from Yahoo Finance
        # Get the last 30 days of data to ensure rolling windows can be calculated
        end_date = datetime.now()
        start_date = end_date - timedelta(days=60)  # Get 60 days to be safe
        
        df = yf.download(ticker, start=start_date, end=end_date, progress=False)
        
        if df.empty:
            return {"error": f"No data available on Yahoo Finance for ticker '{ticker}'."}
        
        # Ensure proper datetime index
        if not isinstance(df.index, pd.DatetimeIndex):
            df['Date'] = pd.to_datetime(df['Date'])
            df.set_index('Date', inplace=True)
        
        df.sort_index(inplace=True)

        # Take a slice of the last ~30 days to ensure rolling windows can be calculated
        latest_data = df.tail(30).copy()

        # 1. Lag Features (autoregressive part)
        # Use the previous 'WINDOW_SIZE' days' prices as features for each price column
        for col in ['Open', 'High', 'Low', 'Close']:
            for i in range(1, 11):  # WINDOW_SIZE is 10
                latest_data[f'{col}_lag_{i}'] = latest_data[col].shift(i)

        # 2. Rolling Window Features
        # Create rolling averages to capture recent trends for each price column
        for col in ['Open', 'High', 'Low', 'Close']:
            latest_data[f'{col}_MA_5'] = latest_data[col].rolling(window=5).mean()
            latest_data[f'{col}_MA_20'] = latest_data[col].rolling(window=20).mean()

        # 3. Volume-based Features
        latest_data['Volume_lag_1'] = latest_data['Volume'].shift(1)
        latest_data['Volume_MA_5'] = latest_data['Volume'].rolling(window=5).mean()

        # Get the very last row, which now contains all the features needed for prediction
        prediction_features = latest_data.tail(1)

        # Ensure the feature DataFrame has the correct columns in the correct order
        prediction_features = prediction_features[features_list]

        # Make the prediction
        predicted_price = model.predict(prediction_features)[0]

        return {
            "ticker": ticker,
            "predicted_close": round(float(predicted_price), 2),
            "horizon_days": horizon
        }

    except FileNotFoundError:
        # Model not found, trigger training
        print(f"Model for ticker '{ticker}' not found. Starting training process...")
        try:
            training_success = train_single_ticker(ticker, lookback_days=365, horizon=horizon)
            if training_success:
                # Try prediction again after training
                print(f"Training completed. Attempting prediction for {ticker}...")
                return predict_stock_price(ticker, horizon=horizon)
            else:
                return {"error": f"Failed to train model for ticker '{ticker}'. No data available or training failed."}
        except Exception as train_error:
            return {"error": f"Model training failed for ticker '{ticker}': {train_error}"}
    except Exception as e:
        return {"error": f"An error occurred during prediction for {ticker}: {e}"}

if __name__ == '__main__':
    sample_ticker = 'AAPL'
    prediction = predict_stock_price(sample_ticker)

    if "error" in prediction:
        print(f"Error: {prediction['error']}")
    else:
        print(f"Prediction for {prediction['ticker']}:")
        print(f"  Predicted Close Price for horizon {prediction.get('horizon_days', 1)}: ${prediction['predicted_close']}")
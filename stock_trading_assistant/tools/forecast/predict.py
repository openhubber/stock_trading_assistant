# Copyright 2025 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Predict the next-day closing price, training a model on demand if needed."""

import joblib

from .features import MODEL_DIR, add_price_features, download_price_history
from .train import train_single_ticker


def predict_stock_price(ticker: str = "AAPL", horizon: int = 1) -> dict:
    """Predict the future closing price for a given stock ticker.

    Args:
        ticker: The stock ticker (e.g., 'AAPL'). Defaults to 'AAPL'.
        horizon: Number of days into the future to predict. Defaults to 1.

    Returns:
        A dictionary with the predicted price or an error message.
    """
    try:
        # Load the trained model and its required features.
        model = joblib.load(MODEL_DIR / f"{ticker}_price_regressor_h{horizon}.joblib")
        features_list = joblib.load(MODEL_DIR / f"{ticker}_features_h{horizon}.joblib")

        # Fetch enough recent data for the rolling windows to be computable.
        df = download_price_history(ticker, lookback_days=60)
        if df.empty:
            return {"error": f"No data available on Yahoo Finance for ticker '{ticker}'."}

        # Keep the most recent ~30 rows, build features, and take the last row.
        latest_data = add_price_features(df.tail(30).copy())
        prediction_features = latest_data.tail(1)[features_list]

        predicted_price = model.predict(prediction_features)[0]

        return {
            "ticker": ticker,
            "predicted_close": round(float(predicted_price), 2),
            "horizon_days": horizon,
        }

    except FileNotFoundError:
        # Model not found, trigger training.
        print(f"Model for ticker '{ticker}' not found. Starting training process...")
        try:
            training_success = train_single_ticker(
                ticker, lookback_days=365, horizon=horizon
            )
            if training_success:
                print(f"Training completed. Attempting prediction for {ticker}...")
                return predict_stock_price(ticker, horizon=horizon)
            return {
                "error": (
                    f"Failed to train model for ticker '{ticker}'. "
                    "No data available or training failed."
                )
            }
        except Exception as train_error:
            return {"error": f"Model training failed for ticker '{ticker}': {train_error}"}
    except Exception as e:
        return {"error": f"An error occurred during prediction for {ticker}: {e}"}


if __name__ == "__main__":
    sample_ticker = "AAPL"
    prediction = predict_stock_price(sample_ticker)

    if "error" in prediction:
        print(f"Error: {prediction['error']}")
    else:
        print(f"Prediction for {prediction['ticker']}:")
        print(
            f"  Predicted Close Price for horizon "
            f"{prediction.get('horizon_days', 1)}: ${prediction['predicted_close']}"
        )

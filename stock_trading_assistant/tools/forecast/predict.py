# app/models/predict.py

import logging

import joblib
from pathlib import Path

# Import the training function
from .train import (
    MarketDataDownloadError,
    NoMarketDataError,
    download_history,
    train_single_ticker,
)

logger = logging.getLogger(__name__)

# --- Configuration ---
MODEL_DIR = Path(__file__).resolve().parent / "models"
PRICES_DIR = Path(__file__).resolve().parent / "data"

# Error kinds returned alongside ``error`` so callers (REST API, MCP tools) can
# map a failure to a meaningful status instead of guessing from the message.
ERROR_NO_DATA = "no_market_data"
ERROR_TRAINING_FAILED = "training_failed"
ERROR_PREDICTION_FAILED = "prediction_failed"


def _error(message: str, error_type: str) -> dict:
    return {"error": message, "error_type": error_type}


def predict_stock_price(
    ticker: str = 'AAPL',
    horizon: int = 1,
    _allow_training: bool = True,
) -> dict:
    """
    Predicts the future closing price for a given stock ticker.

    Args:
        ticker: The stock ticker (e.g., 'AAPL'). Defaults to 'AAPL'.
        horizon: Number of days into the future to predict. Defaults to 1.
        _allow_training: Internal flag; when False a missing model is reported
            instead of triggering another training attempt.

    Returns:
        A dictionary with the predicted price, or ``error`` plus ``error_type``
        (one of ``no_market_data``, ``training_failed``, ``prediction_failed``).
    """
    model_path = MODEL_DIR / f"{ticker}_price_regressor_h{horizon}.joblib"
    features_path = MODEL_DIR / f"{ticker}_features_h{horizon}.joblib"

    if not (model_path.is_file() and features_path.is_file()):
        if not _allow_training:
            return _error(
                f"Model for ticker '{ticker}' is still missing after training "
                f"(expected {model_path}).",
                ERROR_TRAINING_FAILED,
            )
        logger.info("Model for ticker %r not found; starting training.", ticker)
        try:
            train_single_ticker(ticker, lookback_days=365, horizon=horizon)
        except NoMarketDataError as e:
            logger.error("Cannot train model for %r: %s", ticker, e)
            return _error(str(e), ERROR_NO_DATA)
        except Exception as e:
            logger.exception("Model training failed for %r", ticker)
            return _error(
                f"Model training failed for ticker '{ticker}': {e}",
                ERROR_TRAINING_FAILED,
            )
        # Retry once, without training again, so a persistent problem surfaces
        # instead of recursing forever.
        return predict_stock_price(ticker, horizon=horizon, _allow_training=False)

    try:
        # Load the trained model and its required features
        model = joblib.load(model_path)
        features_list = joblib.load(features_path)

        # Download the latest historical data from Yahoo Finance.
        # 60 days keeps enough history for the 20-day rolling windows.
        df = download_history(ticker, lookback_days=60)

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
        missing = [c for c in features_list if c not in prediction_features.columns]
        if missing:
            return _error(
                f"Latest data for '{ticker}' is missing model features: {missing}. "
                "Retrain the model for this ticker.",
                ERROR_PREDICTION_FAILED,
            )
        prediction_features = prediction_features[features_list]
        if prediction_features.isna().to_numpy().any():
            nan_cols = prediction_features.columns[
                prediction_features.isna().any()
            ].tolist()
            return _error(
                f"Not enough recent history for '{ticker}': features {nan_cols} are undefined.",
                ERROR_PREDICTION_FAILED,
            )

        # Make the prediction
        predicted_price = model.predict(prediction_features)[0]

        return {
            "ticker": ticker,
            "predicted_close": round(float(predicted_price), 2),
            "horizon_days": horizon
        }

    except NoMarketDataError as e:
        logger.error("No market data for %r: %s", ticker, e)
        return _error(str(e), ERROR_NO_DATA)
    except MarketDataDownloadError as e:
        logger.exception("Market data download failed for %r", ticker)
        return _error(str(e), ERROR_PREDICTION_FAILED)
    except Exception as e:
        logger.exception("Prediction failed for %r", ticker)
        return _error(
            f"An error occurred during prediction for {ticker}: {e}",
            ERROR_PREDICTION_FAILED,
        )

if __name__ == '__main__':
    logging.basicConfig(format="[%(levelname)s] %(message)s", level=logging.INFO)
    sample_ticker = 'AAPL'
    prediction = predict_stock_price(sample_ticker)

    if "error" in prediction:
        logger.error("Prediction error (%s): %s", prediction.get("error_type"), prediction["error"])
        raise SystemExit(1)
    print(f"Prediction for {prediction['ticker']}:")
    print(f"  Predicted Close Price for horizon {prediction.get('horizon_days', 1)}: ${prediction['predicted_close']}")
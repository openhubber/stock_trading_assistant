# train_predictor.py

import logging
import os
from pathlib import Path

import joblib
import lightgbm as lgb
import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)

# --- Configuration ---
# Paths are anchored to this package so that models are written where
# ``predict.py`` looks for them, regardless of the current working directory.
_PACKAGE_DIR = Path(__file__).resolve().parent
PRICES_DIR = _PACKAGE_DIR / "data"
MODEL_DIR = _PACKAGE_DIR / "models"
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

class NoMarketDataError(RuntimeError):
    """Raised when Yahoo Finance returns no usable history for a ticker."""


class MarketDataDownloadError(RuntimeError):
    """Raised when the Yahoo Finance download itself fails."""


def download_history(ticker: str, lookback_days: int) -> pd.DataFrame:
    """Download and normalize daily history, raising on failure or empty data."""
    end_date = datetime.now()
    start_date = end_date - timedelta(days=lookback_days)

    try:
        df = yf.download(ticker, start=start_date, end=end_date, progress=False)
    except Exception as e:
        raise MarketDataDownloadError(
            f"Failed to download data for {ticker!r} from Yahoo Finance: {e}"
        ) from e

    if df is None or df.empty:
        raise NoMarketDataError(
            f"No data available on Yahoo Finance for ticker {ticker!r}."
        )

    if not isinstance(df.index, pd.DatetimeIndex):
        df['Date'] = pd.to_datetime(df['Date'])
        df.set_index('Date', inplace=True)

    df.sort_index(inplace=True)
    return df


def train_single_ticker(ticker: str, lookback_days: int = 365, horizon: int = PREDICTION_HORIZON) -> bool:
    """
    Train a model for a single ticker.

    Args:
        ticker: The stock ticker symbol (e.g., 'AAPL')
        lookback_days: Number of days of historical data to fetch
        horizon: Number of days into the future to predict

    Returns:
        bool: True once the model and feature list have been written to disk.

    Raises:
        MarketDataDownloadError: The Yahoo Finance download failed.
        NoMarketDataError: Yahoo Finance returned no data, or not enough data to
            build features for the requested horizon.
    """
    logger.info("Training model for %s...", ticker)

    df = download_history(ticker, lookback_days)

    # Create features
    data = create_features(df, prediction_horizon=horizon)

    if data.empty:
        raise NoMarketDataError(
            f"Not enough history for {ticker!r} to build features for horizon {horizon}."
        )

    # Define features (X) and target (y)
    X = data.drop(columns=['target', 'Open', 'High', 'Low', 'Close', 'Volume'])
    y = data['target']

    # Train the model
    logger.info("Training model for %s with %d features...", ticker, len(X.columns))

    model = lgb.LGBMRegressor(
        random_state=42,
        n_estimators=200,      # More estimators for better performance
        learning_rate=0.05,
        num_leaves=31
    )
    model.fit(X, y)

    # Save the trained model and the list of features it expects
    joblib.dump(model, MODEL_DIR / f"{ticker}_price_regressor_h{horizon}.joblib")
    joblib.dump(X.columns.tolist(), MODEL_DIR / f"{ticker}_features_h{horizon}.joblib")

    logger.info("Model for %s saved to %s", ticker, MODEL_DIR)
    return True


def train_all_tickers(
    tickers: list[str] | None = None,
    lookback_days: int = LOOKBACK_DAYS,
    horizon: int = PREDICTION_HORIZON,
) -> dict[str, str]:
    """Train a model per ticker, continuing past individual failures.

    Returns:
        Mapping of ticker to ``"ok"`` or the reason training failed, so callers
        can act on partial failures instead of losing them.
    """
    results: dict[str, str] = {}
    for ticker in tickers or TICKERS:
        try:
            train_single_ticker(ticker, lookback_days=lookback_days, horizon=horizon)
            results[ticker] = "ok"
        except (MarketDataDownloadError, NoMarketDataError) as e:
            logger.error("Skipping %s: %s", ticker, e)
            results[ticker] = str(e)
        except Exception as e:
            logger.exception("Training failed for %s", ticker)
            results[ticker] = f"Unexpected training failure: {e}"

    failed = {t: r for t, r in results.items() if r != "ok"}
    if failed:
        logger.error("Training finished with %d failure(s): %s", len(failed), failed)
    else:
        logger.info("Training complete! All models saved.")
    return results


if __name__ == '__main__':
    logging.basicConfig(format="[%(levelname)s] %(message)s", level=logging.INFO)
    outcome = train_all_tickers()
    if any(status != "ok" for status in outcome.values()):
        raise SystemExit(1)
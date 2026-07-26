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

"""Train per-ticker next-day price regressors and persist them to disk."""

import joblib
import lightgbm as lgb

from .features import (
    MODEL_DIR,
    PREDICTION_HORIZON,
    PRICES_DIR,
    create_features,
    download_price_history,
)

MODEL_DIR.mkdir(parents=True, exist_ok=True)
PRICES_DIR.mkdir(parents=True, exist_ok=True)


def train_single_ticker(
    ticker: str, lookback_days: int = 365, horizon: int = PREDICTION_HORIZON
) -> bool:
    """Train a model for a single ticker.

    Args:
        ticker: The stock ticker symbol (e.g., 'AAPL').
        lookback_days: Number of days of historical data to fetch.
        horizon: Number of days into the future to predict.

    Returns:
        True if training was successful, False otherwise.
    """
    print(f"Training model for {ticker}...")

    try:
        df = download_price_history(ticker, lookback_days=lookback_days)
    except Exception as e:
        print(f"Error downloading data for {ticker}: {e}")
        return False

    if df.empty:
        print(f"Skipping {ticker}: No data available from Yahoo Finance.")
        return False

    data = create_features(df, prediction_horizon=horizon)
    if data.empty:
        print(f"Skipping {ticker}: Not enough data to create features.")
        return False

    # Define features (X) and target (y).
    X = data.drop(columns=["target", "Open", "High", "Low", "Close", "Volume"])
    y = data["target"]

    print(f"Training model for {ticker} with {len(X.columns)} features...")

    model = lgb.LGBMRegressor(
        random_state=42,
        n_estimators=200,
        learning_rate=0.05,
        num_leaves=31,
    )
    model.fit(X, y)

    # Save the trained model and the list of features it expects.
    joblib.dump(model, MODEL_DIR / f"{ticker}_price_regressor_h{horizon}.joblib")
    joblib.dump(X.columns.tolist(), MODEL_DIR / f"{ticker}_features_h{horizon}.joblib")

    print(f"\u2713 Model for {ticker} saved.")
    return True

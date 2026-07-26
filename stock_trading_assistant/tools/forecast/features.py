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

"""Shared feature engineering and data loading for the forecast models.

Both training and prediction build the exact same lag / rolling / volume
features, so the logic lives here to keep the two code paths in sync.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import yfinance as yf

# How many past days of data to use as lag features.
WINDOW_SIZE = 10
# How many days into the future to predict (1 = next day).
PREDICTION_HORIZON = 1

# Shared, package-relative locations for trained models and cached prices so
# training and prediction always read/write the same directories.
MODEL_DIR = Path(__file__).resolve().parent / "models"
PRICES_DIR = Path(__file__).resolve().parent / "data"

_PRICE_COLUMNS = ["Open", "High", "Low", "Close"]
_BASE_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]


def download_price_history(ticker: str, lookback_days: int) -> pd.DataFrame:
    """Download historical OHLCV data from Yahoo Finance with a datetime index.

    Returns an empty DataFrame when Yahoo Finance has no data for ``ticker``.
    """
    end_date = datetime.now()
    start_date = end_date - timedelta(days=lookback_days)

    df = yf.download(ticker, start=start_date, end=end_date, progress=False)
    if df.empty:
        return df

    if not isinstance(df.index, pd.DatetimeIndex):
        df["Date"] = pd.to_datetime(df["Date"])
        df.set_index("Date", inplace=True)

    df.sort_index(inplace=True)
    return df


def add_price_features(df: pd.DataFrame, window_size: int = WINDOW_SIZE) -> pd.DataFrame:
    """Add lag, rolling-average and volume features (no target, no NaN drop)."""
    featured_df = df.copy()

    # 1. Lag features (autoregressive part).
    for col in _PRICE_COLUMNS:
        for i in range(1, window_size + 1):
            featured_df[f"{col}_lag_{i}"] = featured_df[col].shift(i)

    # 2. Rolling-window features capturing recent trends.
    for col in _PRICE_COLUMNS:
        featured_df[f"{col}_MA_5"] = featured_df[col].rolling(window=5).mean()
        featured_df[f"{col}_MA_20"] = featured_df[col].rolling(window=20).mean()

    # 3. Volume-based features.
    featured_df["Volume_lag_1"] = featured_df["Volume"].shift(1)
    featured_df["Volume_MA_5"] = featured_df["Volume"].rolling(window=5).mean()

    return featured_df


def create_features(
    df: pd.DataFrame, prediction_horizon: int = PREDICTION_HORIZON
) -> pd.DataFrame:
    """Build the labelled training frame: features + shifted target, NaNs dropped."""
    featured_df = add_price_features(df[_BASE_COLUMNS].copy())

    # Target: the closing price ``prediction_horizon`` days in the future.
    featured_df["target"] = featured_df["Close"].shift(-prediction_horizon)

    # Drop rows with NaNs created by shifts / rolling windows.
    featured_df.dropna(inplace=True)
    return featured_df

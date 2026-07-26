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

"""Unit tests for the forecast training utilities."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from stock_trading_assistant.tools.forecast import train as train_mod


def _price_frame(rows: int = 120) -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=rows, freq="D")
    base = np.linspace(100.0, 200.0, rows)
    return pd.DataFrame(
        {
            "Open": base,
            "High": base + 1.0,
            "Low": base - 1.0,
            "Close": base + 0.5,
            "Volume": np.arange(rows, dtype=float) + 1_000.0,
        },
        index=idx,
    )


def test_create_features_builds_lags_rollings_and_target() -> None:
    df = _price_frame()
    featured = train_mod.create_features(df, prediction_horizon=1)

    for col in ["Open", "High", "Low", "Close"]:
        for i in range(1, train_mod.WINDOW_SIZE + 1):
            assert f"{col}_lag_{i}" in featured.columns
        assert f"{col}_MA_5" in featured.columns
        assert f"{col}_MA_20" in featured.columns
    assert "Volume_lag_1" in featured.columns
    assert "Volume_MA_5" in featured.columns

    # Target is the close price shifted `horizon` days into the future.
    assert featured["target"].iloc[0] == pytest.approx(
        df["Close"].loc[featured.index[1]]
    )
    # dropna() removes the rows without a full 20-day rolling window / target.
    assert not featured.isna().any().any()
    assert len(featured) == len(df) - 20


def test_create_features_respects_horizon() -> None:
    df = _price_frame()
    featured = train_mod.create_features(df, prediction_horizon=3)
    assert featured["target"].iloc[0] == pytest.approx(
        df["Close"].loc[featured.index[3]]
    )
    assert len(featured) == len(df) - 22


def test_create_features_empty_when_history_too_short() -> None:
    assert train_mod.create_features(_price_frame(rows=5)).empty


def test_train_single_ticker_saves_model_and_features(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(train_mod.yf, "download", lambda *a, **k: _price_frame())
    monkeypatch.setattr(train_mod, "MODEL_DIR", str(tmp_path))

    dumped: list[tuple[object, str]] = []
    monkeypatch.setattr(
        train_mod.joblib, "dump", lambda obj, path: dumped.append((obj, path))
    )

    assert train_mod.train_single_ticker("AAPL", lookback_days=200, horizon=2) is True

    assert [Path(p).name for _, p in dumped] == [
        "AAPL_price_regressor_h2.joblib",
        "AAPL_features_h2.joblib",
    ]
    model, features = dumped[0][0], dumped[1][0]
    assert hasattr(model, "predict")
    assert isinstance(features, list)
    # Raw price/volume columns are dropped from the feature set.
    assert not {"Open", "High", "Low", "Close", "Volume", "target"} & set(features)


def test_train_single_ticker_returns_false_when_no_data(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(train_mod.yf, "download", lambda *a, **k: pd.DataFrame())
    assert train_mod.train_single_ticker("NOPE") is False


def test_train_single_ticker_returns_false_on_download_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def boom(*_args: object, **_kwargs: object) -> pd.DataFrame:
        raise RuntimeError("network down")

    monkeypatch.setattr(train_mod.yf, "download", boom)
    assert train_mod.train_single_ticker("AAPL") is False


def test_train_single_ticker_returns_false_when_features_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        train_mod.yf, "download", lambda *a, **k: _price_frame(rows=5)
    )
    assert train_mod.train_single_ticker("AAPL") is False


def test_train_single_ticker_sets_datetime_index_from_date_column(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    df = _price_frame().reset_index(names="Date")
    df["Date"] = df["Date"].astype(str)
    monkeypatch.setattr(train_mod.yf, "download", lambda *a, **k: df)
    monkeypatch.setattr(train_mod, "MODEL_DIR", str(tmp_path))
    monkeypatch.setattr(train_mod.joblib, "dump", lambda *a, **k: None)

    assert train_mod.train_single_ticker("AAPL") is True

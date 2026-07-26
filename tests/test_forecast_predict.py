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

"""Unit tests for :mod:`stock_trading_assistant.tools.forecast.predict`."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from stock_trading_assistant.tools.forecast import predict as predict_mod

FEATURES = [f"Close_lag_{i}" for i in range(1, 11)] + ["Volume_MA_5"]


class _StubModel:
    def __init__(self, value: float = 123.456) -> None:
        self.value = value
        self.seen: pd.DataFrame | None = None

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        self.seen = frame
        return np.array([self.value])


def _price_frame(rows: int = 40) -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=rows, freq="D")
    base = np.linspace(100.0, 150.0, rows)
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


@pytest.fixture()
def stub_model(monkeypatch: pytest.MonkeyPatch) -> _StubModel:
    """Serve a stub model + feature list from ``joblib.load``."""
    model = _StubModel()

    def fake_load(path: Path) -> object:
        return FEATURES if "_features_" in Path(path).name else model

    monkeypatch.setattr(predict_mod.joblib, "load", fake_load)
    monkeypatch.setattr(predict_mod.yf, "download", lambda *a, **k: _price_frame())
    return model


def test_predict_stock_price_returns_rounded_prediction(stub_model: _StubModel) -> None:
    result = predict_mod.predict_stock_price("AAPL", horizon=1)

    assert result == {"ticker": "AAPL", "predicted_close": 123.46, "horizon_days": 1}
    assert stub_model.seen is not None
    # Only the model's expected features, in order, are passed to predict().
    assert list(stub_model.seen.columns) == FEATURES
    assert len(stub_model.seen) == 1


def test_predict_stock_price_sets_datetime_index_from_date_column(
    monkeypatch: pytest.MonkeyPatch, stub_model: _StubModel
) -> None:
    df = _price_frame().reset_index(names="Date")
    df["Date"] = df["Date"].astype(str)
    monkeypatch.setattr(predict_mod.yf, "download", lambda *a, **k: df)

    result = predict_mod.predict_stock_price("AAPL")

    assert result["predicted_close"] == 123.46
    assert stub_model.seen is not None
    assert isinstance(stub_model.seen.index, pd.DatetimeIndex)


def test_predict_stock_price_errors_when_no_market_data(
    monkeypatch: pytest.MonkeyPatch, stub_model: _StubModel
) -> None:
    monkeypatch.setattr(predict_mod.yf, "download", lambda *a, **k: pd.DataFrame())

    result = predict_mod.predict_stock_price("FAKE")
    assert "No data available" in result["error"]


def test_predict_stock_price_wraps_unexpected_errors(
    monkeypatch: pytest.MonkeyPatch, stub_model: _StubModel
) -> None:
    def boom(*_args: object, **_kwargs: object) -> pd.DataFrame:
        raise ValueError("yahoo exploded")

    monkeypatch.setattr(predict_mod.yf, "download", boom)

    result = predict_mod.predict_stock_price("AAPL")
    assert "yahoo exploded" in result["error"]
    assert "AAPL" in result["error"]


def test_predict_stock_price_trains_then_retries_when_model_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    def fake_load(path: Path) -> object:
        if not calls:
            raise FileNotFoundError(path)
        return FEATURES if "_features_" in Path(path).name else _StubModel(10.0)

    def fake_train(ticker: str, lookback_days: int, horizon: int) -> bool:
        calls.append(ticker)
        return True

    monkeypatch.setattr(predict_mod.joblib, "load", fake_load)
    monkeypatch.setattr(predict_mod.yf, "download", lambda *a, **k: _price_frame())
    monkeypatch.setattr(predict_mod, "train_single_ticker", fake_train)

    result = predict_mod.predict_stock_price("MSFT", horizon=2)

    assert calls == ["MSFT"]
    assert result == {"ticker": "MSFT", "predicted_close": 10.0, "horizon_days": 2}


def test_predict_stock_price_reports_failed_training(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        predict_mod.joblib, "load", lambda path: (_ for _ in ()).throw(FileNotFoundError())
    )
    monkeypatch.setattr(predict_mod, "train_single_ticker", lambda *a, **k: False)

    result = predict_mod.predict_stock_price("NOPE")
    assert "Failed to train model" in result["error"]


def test_predict_stock_price_reports_training_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def boom(*_args: object, **_kwargs: object) -> bool:
        raise RuntimeError("training crashed")

    monkeypatch.setattr(
        predict_mod.joblib, "load", lambda path: (_ for _ in ()).throw(FileNotFoundError())
    )
    monkeypatch.setattr(predict_mod, "train_single_ticker", boom)

    result = predict_mod.predict_stock_price("NOPE")
    assert "Model training failed" in result["error"]
    assert "training crashed" in result["error"]

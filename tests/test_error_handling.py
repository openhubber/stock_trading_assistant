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

"""Tests that tool failures are reported instead of silently swallowed."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from stock_trading_assistant.tools.compliance import retrieval_tool, store
from stock_trading_assistant.tools.forecast import predict, train

# ``stock_trading_assistant.tools`` re-exports the FastAPI instance as ``app``,
# so the module itself has to be fetched explicitly.
tools_app = importlib.import_module("stock_trading_assistant.tools.app")


def test_predict_reports_missing_market_data(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*_args: object, **_kwargs: object) -> bool:
        raise train.NoMarketDataError("No data available on Yahoo Finance for 'NOPE'.")

    monkeypatch.setattr(predict, "train_single_ticker", fail)

    result = predict.predict_stock_price("NOPE")

    assert result["error_type"] == predict.ERROR_NO_DATA
    assert "NOPE" in result["error"]


def test_predict_does_not_retrain_forever(monkeypatch: pytest.MonkeyPatch) -> None:
    """A training run that leaves no model must fail once, not recurse."""
    calls: list[str] = []

    def fake_train(ticker: str, **_kwargs: object) -> bool:
        calls.append(ticker)
        return True

    monkeypatch.setattr(predict, "train_single_ticker", fake_train)

    result = predict.predict_stock_price("STILLMISSING")

    assert calls == ["STILLMISSING"]
    assert result["error_type"] == predict.ERROR_TRAINING_FAILED


def test_forecast_endpoint_returns_error_status(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        tools_app,
        "predict_stock_price",
        lambda **_kwargs: {"error": "boom", "error_type": predict.ERROR_PREDICTION_FAILED},
    )

    with TestClient(tools_app.app) as client:
        response = client.get("/api/v1/predict/next-day/AAPL")

    assert response.status_code == 502
    assert response.json()["detail"]["error_type"] == predict.ERROR_PREDICTION_FAILED


def test_compliance_endpoint_returns_not_found_without_index(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        tools_app,
        "retrieve_compliance_policy_context",
        lambda **_kwargs: {
            "error": "index missing",
            "error_type": retrieval_tool.ERROR_INDEX_UNAVAILABLE,
            "chunks": [],
            "formatted_context": "",
        },
    )

    with TestClient(tools_app.app) as client:
        response = client.post(
            "/api/v1/compliance/search", json={"search_query": "risk disclosure"}
        )

    assert response.status_code == 404


def test_search_policy_chunks_raises_when_index_missing(tmp_path: Path) -> None:
    with pytest.raises(store.PolicyIndexError, match="No policy index"):
        store.search_policy_chunks("anything", index_path=tmp_path / "missing.json")


def test_load_index_raises_on_corrupt_file(tmp_path: Path) -> None:
    corrupt = tmp_path / "index.json"
    corrupt.write_text("{not json", encoding="utf-8")

    with pytest.raises(store.PolicyIndexError, match="unreadable"):
        store.load_index(corrupt)


def test_search_policy_chunks_rejects_dimension_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    index = tmp_path / "index.json"
    index.write_text(
        json.dumps(
            {
                "embedding_model": store._EMBED_MODEL,
                "chunks": [
                    {
                        "chunk_id": "a:0",
                        "rule_id": "SEC-1",
                        "source_file": "a.md",
                        "text": "text",
                        "embedding": [0.1, 0.2, 0.3],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(store, "_embed_batch", lambda _texts: [[0.1, 0.2]])

    with pytest.raises(store.PolicyIndexError, match="dimension"):
        store.search_policy_chunks("query", index_path=index)


def test_retrieval_tool_labels_index_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*_args: object, **_kwargs: object) -> list[dict[str, object]]:
        raise store.PolicyIndexError("index gone")

    monkeypatch.setattr(retrieval_tool, "search_policy_chunks", fail)

    result = retrieval_tool.retrieve_compliance_policy_context("risk disclosure")

    assert result["error_type"] == retrieval_tool.ERROR_INDEX_UNAVAILABLE
    assert result["chunks"] == []


def test_retrieval_tool_distinguishes_empty_results(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(retrieval_tool, "search_policy_chunks", lambda *_a, **_k: [])

    result = retrieval_tool.retrieve_compliance_policy_context("risk disclosure")

    assert "error" not in result
    assert "warning" in result

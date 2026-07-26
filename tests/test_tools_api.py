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

"""Unit tests for the unified tools REST API (forecast + compliance)."""

import importlib
from typing import Any

import pytest
from starlette.testclient import TestClient

# ``stock_trading_assistant.tools.__init__`` re-exports the FastAPI instance as
# ``app``, so the module itself has to be imported explicitly.
tools_app = importlib.import_module("stock_trading_assistant.tools.app")


@pytest.fixture()
def client() -> TestClient:
    return TestClient(tools_app.app)


def test_health(client: TestClient) -> None:
    assert client.get("/health").json() == {
        "status": "ok",
        "service": "stock_trading_assistant_tools",
    }


def test_predict_next_day_get_passes_ticker(
    monkeypatch: pytest.MonkeyPatch, client: TestClient
) -> None:
    monkeypatch.setattr(
        tools_app, "predict_stock_price", lambda ticker: {"ticker": ticker, "predicted_close": 1.0}
    )

    r = client.get("/api/v1/predict/next-day/MSFT")

    assert r.status_code == 200
    assert r.json() == {"ticker": "MSFT", "predicted_close": 1.0}


def test_predict_next_day_post_defaults_to_aapl(
    monkeypatch: pytest.MonkeyPatch, client: TestClient
) -> None:
    monkeypatch.setattr(tools_app, "predict_stock_price", lambda ticker: {"ticker": ticker})

    assert client.post("/api/v1/predict/next-day", json={}).json() == {"ticker": "AAPL"}
    assert client.post("/api/v1/predict/next-day", json={"ticker": "TSLA"}).json() == {
        "ticker": "TSLA"
    }


def test_predict_next_day_surfaces_tool_errors(
    monkeypatch: pytest.MonkeyPatch, client: TestClient
) -> None:
    monkeypatch.setattr(
        tools_app, "predict_stock_price", lambda ticker: {"error": "no model"}
    )

    r = client.get("/api/v1/predict/next-day/NOPE")
    assert r.status_code == 200
    assert r.json() == {"error": "no model"}


def test_compliance_search_forwards_query_and_top_k(
    monkeypatch: pytest.MonkeyPatch, client: TestClient
) -> None:
    seen: dict[str, Any] = {}

    def fake_retrieve(search_query: str, top_k: int) -> dict[str, Any]:
        seen.update(search_query=search_query, top_k=top_k)
        return {"chunks": [], "formatted_context": ""}

    monkeypatch.setattr(tools_app, "retrieve_compliance_policy_context", fake_retrieve)

    r = client.post(
        "/api/v1/compliance/search", json={"search_query": "risk disclosure", "top_k": 3}
    )

    assert r.status_code == 200
    assert seen == {"search_query": "risk disclosure", "top_k": 3}


def test_compliance_search_defaults_top_k(
    monkeypatch: pytest.MonkeyPatch, client: TestClient
) -> None:
    seen: dict[str, Any] = {}
    monkeypatch.setattr(
        tools_app,
        "retrieve_compliance_policy_context",
        lambda search_query, top_k: seen.update(top_k=top_k) or {},
    )

    client.post("/api/v1/compliance/search", json={"search_query": "q"})
    assert seen == {"top_k": 6}


@pytest.mark.parametrize("payload", [{}, {"search_query": "q", "top_k": 0}, {"top_k": 51}])
def test_compliance_search_validates_payload(
    client: TestClient, payload: dict[str, Any]
) -> None:
    assert client.post("/api/v1/compliance/search", json=payload).status_code == 422


def test_main_uses_env_host_and_port(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}
    monkeypatch.setattr(
        tools_app.uvicorn, "run", lambda app, host, port: captured.update(host=host, port=port)
    )
    monkeypatch.setenv("STOCK_TRADING_ASSISTANT_API_HOST", "127.0.0.1")
    monkeypatch.setenv("STOCK_TRADING_ASSISTANT_API_PORT", "9001")

    tools_app.main()
    assert captured == {"host": "127.0.0.1", "port": 9001}


def test_main_falls_back_to_legacy_port_env(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}
    monkeypatch.setattr(
        tools_app.uvicorn, "run", lambda app, host, port: captured.update(host=host, port=port)
    )
    monkeypatch.delenv("STOCK_TRADING_ASSISTANT_API_HOST", raising=False)
    monkeypatch.delenv("STOCK_TRADING_ASSISTANT_API_PORT", raising=False)
    monkeypatch.setenv("FINANCIAL_ADVISOR_API_PORT", "9002")

    tools_app.main()
    assert captured == {"host": "0.0.0.0", "port": 9002}


def test_main_defaults_to_port_8090(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}
    monkeypatch.setattr(
        tools_app.uvicorn, "run", lambda app, host, port: captured.update(port=port)
    )
    for var in (
        "STOCK_TRADING_ASSISTANT_API_HOST",
        "STOCK_TRADING_ASSISTANT_API_PORT",
        "FINANCIAL_ADVISOR_API_PORT",
    ):
        monkeypatch.delenv(var, raising=False)

    tools_app.main()
    assert captured == {"port": 8090}

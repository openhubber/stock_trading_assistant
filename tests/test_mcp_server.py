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

"""Unit tests for the unified MCP server tools (HTTP calls are stubbed)."""

import json
from typing import Any

import httpx
import pytest

from stock_trading_assistant.tools import mcp_server

_BASE_URL_VARS = (
    "STOCK_TRADING_ASSISTANT_API_BASE_URL",
    "FINANCIAL_ADVISOR_API_BASE_URL",
    "STOCK_FORECAST_API_BASE_URL",
)

# The MCP decorators wrap the plain functions; `.fn` is the undecorated callable.
predict_stock_price = mcp_server.predict_stock_price.fn
retrieve_compliance_policy_context = mcp_server.retrieve_compliance_policy_context.fn


@pytest.fixture(autouse=True)
def clear_base_url_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in _BASE_URL_VARS:
        monkeypatch.delenv(var, raising=False)


def _stub_transport(
    monkeypatch: pytest.MonkeyPatch,
    handler: Any,
) -> list[httpx.Request]:
    """Route every httpx.Client request through `handler`, recording requests."""
    requests: list[httpx.Request] = []

    def capture(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return handler(request)

    original_init = httpx.Client.__init__

    def patched_init(self: httpx.Client, **kwargs: Any) -> None:
        original_init(self, transport=httpx.MockTransport(capture), **kwargs)

    monkeypatch.setattr(httpx.Client, "__init__", patched_init)
    return requests


def test_api_base_url_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    assert mcp_server._api_base_url() == mcp_server._DEFAULT_API_BASE


@pytest.mark.parametrize("var", _BASE_URL_VARS)
def test_api_base_url_env_overrides_strip_trailing_slash(
    monkeypatch: pytest.MonkeyPatch, var: str
) -> None:
    monkeypatch.setenv(var, "  http://tools.example:9000/  ")
    assert mcp_server._api_base_url() == "http://tools.example:9000"


def test_api_base_url_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STOCK_FORECAST_API_BASE_URL", "http://legacy")
    monkeypatch.setenv("STOCK_TRADING_ASSISTANT_API_BASE_URL", "http://primary")
    assert mcp_server._api_base_url() == "http://primary"


def test_predict_stock_price_returns_api_payload(monkeypatch: pytest.MonkeyPatch) -> None:
    requests = _stub_transport(
        monkeypatch, lambda r: httpx.Response(200, json={"ticker": "BRK.B"})
    )

    assert predict_stock_price("BRK.B") == {"ticker": "BRK.B"}
    assert requests[0].url.path == "/api/v1/predict/next-day/BRK.B"


def test_predict_stock_price_url_encodes_ticker(monkeypatch: pytest.MonkeyPatch) -> None:
    requests = _stub_transport(monkeypatch, lambda r: httpx.Response(200, json={}))

    predict_stock_price("A/B")
    assert requests[0].url.raw_path.endswith(b"/api/v1/predict/next-day/A%2FB")


def test_predict_stock_price_rejects_non_dict_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_transport(monkeypatch, lambda r: httpx.Response(200, json=[1, 2]))
    assert "Unexpected API response type: list" in predict_stock_price()["error"]


def test_predict_stock_price_reports_http_error(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_transport(monkeypatch, lambda r: httpx.Response(503, text="down"))
    assert predict_stock_price()["error"] == "Forecast API HTTP 503: down"


def test_predict_stock_price_reports_unreachable_api(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    _stub_transport(monkeypatch, refuse)

    error = predict_stock_price()["error"]
    assert "Tools API unreachable" in error
    assert mcp_server._DEFAULT_API_BASE in error


def test_retrieve_compliance_policy_context_posts_query(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests = _stub_transport(
        monkeypatch, lambda r: httpx.Response(200, json={"chunks": [], "formatted_context": ""})
    )

    result = retrieve_compliance_policy_context("risk disclosure", top_k=3)

    assert result == {"chunks": [], "formatted_context": ""}
    assert requests[0].method == "POST"
    assert requests[0].url.path == "/api/v1/compliance/search"
    assert json.loads(requests[0].content) == {
        "search_query": "risk disclosure",
        "top_k": 3,
    }


def test_retrieve_compliance_rejects_non_dict_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_transport(monkeypatch, lambda r: httpx.Response(200, json="nope"))
    assert "Unexpected API response: str" in retrieve_compliance_policy_context("q")["error"]


def test_retrieve_compliance_reports_http_error(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_transport(monkeypatch, lambda r: httpx.Response(500, text="boom"))
    assert retrieve_compliance_policy_context("q")["error"] == (
        "Compliance API HTTP 500: boom"
    )


def test_retrieve_compliance_reports_unreachable_api(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    _stub_transport(monkeypatch, refuse)
    assert "Tools API unreachable" in retrieve_compliance_policy_context("q")["error"]


def test_main_runs_http_transport_with_env_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    def fake_run_async(transport: str, host: str, port: int) -> str:
        captured.update(transport=transport, host=host, port=port)
        return "served"

    monkeypatch.setattr(mcp_server.mcp, "run_async", fake_run_async)
    monkeypatch.setattr(mcp_server.asyncio, "run", lambda coro: coro)
    monkeypatch.setenv("STOCK_TRADING_ASSISTANT_MCP_HOST", "127.0.0.1")
    monkeypatch.setenv("PORT", "8123")

    mcp_server.main()

    assert captured == {"transport": "http", "host": "127.0.0.1", "port": 8123}


def test_main_defaults_host_and_port(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}
    monkeypatch.setattr(
        mcp_server.mcp,
        "run_async",
        lambda transport, host, port: captured.update(host=host, port=port),
    )
    monkeypatch.setattr(mcp_server.asyncio, "run", lambda coro: coro)
    monkeypatch.delenv("STOCK_TRADING_ASSISTANT_MCP_HOST", raising=False)
    monkeypatch.delenv("PORT", raising=False)

    mcp_server.main()

    assert captured == {"host": "0.0.0.0", "port": 8080}

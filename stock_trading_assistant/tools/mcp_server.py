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

"""Unified FastMCP HTTP server: forecast + compliance tools (call the unified REST API)."""

import asyncio
import logging
import os
import sys
from pathlib import Path
from urllib.parse import quote

if not __package__:
    _project_root = Path(__file__).resolve().parents[2]
    if str(_project_root) not in sys.path:
        sys.path.insert(0, str(_project_root))

import httpx
from fastmcp import FastMCP

logger = logging.getLogger(__name__)
logging.basicConfig(format="[%(levelname)s] %(message)s", level=logging.INFO)

mcp = FastMCP("Stock trading assistant tools")

_DEFAULT_API_BASE = "http://127.0.0.1:8090"


def _api_base_url() -> str:
    return (
        os.getenv("STOCK_TRADING_ASSISTANT_API_BASE_URL", "").strip()
        or os.getenv("FINANCIAL_ADVISOR_API_BASE_URL", "").strip()  # fallback for backward compatibility
        or os.getenv("STOCK_FORECAST_API_BASE_URL", "").strip()
        or _DEFAULT_API_BASE
    ).rstrip("/")


def _api_headers() -> dict[str, str]:
    """Forward the tools-API key when configured so MCP calls pass authentication."""
    key = os.getenv("STOCK_TRADING_ASSISTANT_API_KEY", "").strip()
    return {"X-API-Key": key} if key else {}


@mcp.tool()
def predict_stock_price(ticker: str = "AAPL") -> dict:
    """Predict the future closing price for a stock ticker.

    Calls the unified tools REST API. Returns ticker and predicted_close, or error.

    Args:
        ticker: Stock symbol (e.g. AAPL). Defaults to AAPL.
    """
    base = _api_base_url()
    url = f"{base}/api/v1/predict/next-day/{quote(ticker, safe='')}"
    try:
        with httpx.Client(timeout=60.0) as client:
            response = client.get(url, headers=_api_headers())
            response.raise_for_status()
            data = response.json()
            if isinstance(data, dict):
                return data
            return {"error": f"Unexpected API response type: {type(data).__name__}"}
    except httpx.HTTPStatusError as e:
        return {
            "error": f"Forecast API HTTP {e.response.status_code}: {e.response.text[:500]}"
        }
    except httpx.RequestError as e:
        return {
            "error": (
                f"Tools API unreachable at {base!r}: {e}. "
                "Start: python -m stock_trading_assistant.tools.app"
            )
        }


@mcp.tool()
def retrieve_compliance_policy_context(
    search_query: str,
    top_k: int = 6,
) -> dict:
    """Retrieve relevant compliance policy excerpts via semantic search over ingested rules.

    Calls the unified tools REST API (same behavior as the in-process ADK tool).

    Args:
        search_query: Focused query (e.g. risk disclosure, marketing claims).
        top_k: Number of chunks to return (default 6).
    """
    base = _api_base_url()
    url = f"{base}/api/v1/compliance/search"
    try:
        with httpx.Client(timeout=120.0) as client:
            response = client.post(
                url,
                json={"search_query": search_query, "top_k": top_k},
                headers=_api_headers(),
            )
            response.raise_for_status()
            data = response.json()
            if isinstance(data, dict):
                return data
            return {"error": f"Unexpected API response: {type(data).__name__}"}
    except httpx.HTTPStatusError as e:
        return {
            "error": f"Compliance API HTTP {e.response.status_code}: {e.response.text[:500]}"
        }
    except httpx.RequestError as e:
        return {
            "error": (
                f"Tools API unreachable at {base!r}: {e}. "
                "Start: python -m stock_trading_assistant.tools.app"
            )
        }


def main() -> None:
    host = os.getenv("STOCK_TRADING_ASSISTANT_MCP_HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8080"))
    logger.info(
        "Stock trading assistant MCP (HTTP): http://%s:%s — ADK URL e.g. http://127.0.0.1:%s/mcp",
        host,
        port,
        port,
    )
    asyncio.run(mcp.run_async(transport="http", host=host, port=port))


if __name__ == "__main__":
    main()

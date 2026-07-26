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

"""Single FastAPI app: forecast prediction + compliance semantic search."""

import logging
import os
import sys
from pathlib import Path

if not __package__:
    _project_root = Path(__file__).resolve().parents[3]
    if str(_project_root) not in sys.path:
        sys.path.insert(0, str(_project_root))

import uvicorn
from fastapi import Depends, FastAPI
from pydantic import BaseModel, Field

from stock_trading_assistant.security import require_api_key
from stock_trading_assistant.tools.compliance.retrieval_tool import (
    retrieve_compliance_policy_context,
)
from stock_trading_assistant.tools.forecast.predict import predict_stock_price

logger = logging.getLogger(__name__)
logging.basicConfig(format="[%(levelname)s] %(message)s", level=logging.INFO)

app = FastAPI(
    title="Financial advisor tools API",
    version="1.0.0",
    description=(
        "Unified REST API: next-day price forecast and compliance policy RAG search "
        "(backs the combined MCP server)."
    ),
)

_api_key_auth = require_api_key("STOCK_TRADING_ASSISTANT_API_KEY")


class PredictNextDayRequest(BaseModel):
    ticker: str = Field(default="AAPL", description="Stock symbol, e.g. AAPL")


class ComplianceSearchRequest(BaseModel):
    search_query: str = Field(description="Natural-language query for policy retrieval")
    top_k: int = Field(default=6, ge=1, le=50)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "stock_trading_assistant_tools"}


@app.get("/api/v1/predict/next-day/{ticker}", dependencies=[Depends(_api_key_auth)])
def predict_next_day_get(ticker: str) -> dict:
    """Return prediction JSON; may include ``error`` if models or data are missing."""
    return predict_stock_price(ticker=ticker)


@app.post("/api/v1/predict/next-day", dependencies=[Depends(_api_key_auth)])
def predict_next_day_post(body: PredictNextDayRequest) -> dict:
    """Same as GET with ticker in JSON body."""
    return predict_stock_price(ticker=body.ticker)


@app.post("/api/v1/compliance/search", dependencies=[Depends(_api_key_auth)])
def compliance_search_post(body: ComplianceSearchRequest) -> dict:
    """Semantic search over ingested policy chunks (same payload as MCP tool)."""
    return retrieve_compliance_policy_context(
        search_query=body.search_query,
        top_k=body.top_k,
    )


def main() -> None:
    host = os.getenv("STOCK_TRADING_ASSISTANT_API_HOST", "0.0.0.0")
    port = int(
        os.getenv(
            "STOCK_TRADING_ASSISTANT_API_PORT",
            os.getenv("FINANCIAL_ADVISOR_API_PORT", "8090"),  # fallback for backward compatibility
        )
    )
    logger.info("Financial advisor tools REST API: http://%s:%s", host, port)
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main()

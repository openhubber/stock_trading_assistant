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

"""stock_forecaster_agent for forecasting stock prices"""

import os

from google.adk import Agent
from google.adk.tools.mcp_tool import MCPToolset, StreamableHTTPConnectionParams

from . import prompt

MODEL = "gemini-2.5-pro"

# FastMCP HTTP transport exposes the MCP endpoint at ``/mcp`` (same convention as currency-agent).
_DEFAULT_STOCK_FORECAST_MCP_URL = "http://127.0.0.1:8080/mcp"


def _stock_forecast_mcp_toolset() -> MCPToolset:
    """MCP tools via HTTP; start the server with ``python -m stock_trading_assistant.tools.mcp_server``."""
    url = os.getenv("STOCK_FORECAST_MCP_URL", _DEFAULT_STOCK_FORECAST_MCP_URL).strip()
    return MCPToolset(connection_params=StreamableHTTPConnectionParams(url=url))


stock_forecaster_agent = Agent(
    model=MODEL,
    name="stock_forecaster_agent",
    instruction=prompt.STOCK_FORECASTER_PROMPT,
    output_key="stock_forecaster_output",
    tools=[_stock_forecast_mcp_toolset()],
)

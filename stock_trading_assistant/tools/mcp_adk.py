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

"""Shared ADK MCPToolset for the unified financial-advisor MCP HTTP server."""

import os

from google.adk.tools.mcp_tool import MCPToolset, StreamableHTTPConnectionParams

_DEFAULT_MCP_URL = "http://127.0.0.1:8080/mcp"


def stock_trading_assistant_mcp_toolset() -> MCPToolset:
    """Loads all tools from the unified MCP server (forecast + compliance)."""
    url = (
        os.getenv("STOCK_TRADING_ASSISTANT_MCP_URL", "").strip()
        or os.getenv("FINANCIAL_ADVISOR_MCP_URL", "").strip()  # fallback for backward compatibility
        or os.getenv("STOCK_FORECAST_MCP_URL", "").strip()
        or _DEFAULT_MCP_URL
    )
    return MCPToolset(connection_params=StreamableHTTPConnectionParams(url=url))

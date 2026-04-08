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

"""Finance compliance subagent: RAG via unified MCP + structured compliance result."""

from google.adk.agents import Agent

from stock_trading_assistant.tools.compliance import ComplianceCheckResult
from stock_trading_assistant.tools.mcp_adk import stock_trading_assistant_mcp_toolset

from . import prompt

MODEL = "gemini-2.5-pro"

finance_compliance_agent = Agent(
    model=MODEL,
    name="finance_compliance_agent",
    description=(
        "Reviews the combined advisory report against ingested policy excerpts via the unified "
        "MCP retrieval tool; returns structured compliance findings (not legal advice)."
    ),
    instruction=prompt.FINANCE_COMPLIANCE_PROMPT,
    tools=[stock_trading_assistant_mcp_toolset()],
    output_schema=ComplianceCheckResult,
    output_key="compliance_check_output",
)

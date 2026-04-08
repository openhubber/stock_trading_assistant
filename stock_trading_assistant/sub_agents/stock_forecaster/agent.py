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

from google.adk import Agent

from stock_trading_assistant.tools.mcp_adk import stock_trading_assistant_mcp_toolset

from . import prompt

MODEL = "gemini-2.5-pro"

stock_forecaster_agent = Agent(
    model=MODEL,
    name="stock_forecaster_agent",
    instruction=prompt.STOCK_FORECASTER_PROMPT,
    output_key="stock_forecaster_output",
    tools=[stock_trading_assistant_mcp_toolset()],
)

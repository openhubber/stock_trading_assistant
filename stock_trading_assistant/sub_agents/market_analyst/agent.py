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

"""market_analyst_agent for orchestrating market analysis using sub-agents"""

from google.adk.agents import LlmAgent
from google.adk.tools.agent_tool import AgentTool
from . import prompt

from .fundamental_analyst import fundamental_analyst_agent
from .technical_analyst import technical_analyst_agent
from .social_analyst import social_analyst_agent
from .news_analyst import news_analyst_agent

MODEL = "gemini-2.5-pro"

market_analyst_agent = LlmAgent(
    model=MODEL,
    name="market_analyst_agent",
    instruction=prompt.MARKET_ANALYST_PROMPT,
    output_key="market_data_analysis_output",
    tools=[
        AgentTool(agent=fundamental_analyst_agent),
        AgentTool(agent=technical_analyst_agent),
        AgentTool(agent=social_analyst_agent),
        AgentTool(agent=news_analyst_agent),
    ],
)

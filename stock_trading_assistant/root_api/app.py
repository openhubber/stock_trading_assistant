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

"""FastAPI REST server for the root financial advisor agent."""

from __future__ import annotations

import logging
import os
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

if not __package__:
    _root = Path(__file__).resolve().parents[2]
    if str(_root) not in sys.path:
        sys.path.insert(0, str(_root))

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from google.adk.runners import InMemoryRunner
from google.genai.types import Part, UserContent
from pydantic import BaseModel, Field

from stock_trading_assistant.agent import root_agent
from stock_trading_assistant.common import configure_logging

logger = logging.getLogger(__name__)
configure_logging()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    logger.info("Loading root agent (financial_coordinator)...")
    runner = InMemoryRunner(agent=root_agent)
    app.state.runner = runner
    logger.info("Root agent API ready (app_name=%s).", runner.app_name)
    yield


app = FastAPI(
    title="Financial Advisor — root agent API",
    version="1.0.0",
    description=(
        "REST wrapper around the ADK `root_agent` (`financial_coordinator`). "
        "Requires the same credentials and sidecar services (MCP, tools API) as `adk run`."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("ROOT_AGENT_CORS_ORIGINS", "*").split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    """User message for the coordinator."""

    message: str = Field(min_length=1, description="User utterance / instruction.")
    user_id: str = Field(default="rest_api_user", description="Stable user id for session scoping.")
    session_id: str | None = Field(
        default=None,
        description="Existing session id for multi-turn; omit to start a new session.",
    )


class ChatResponse(BaseModel):
    reply: str
    status: str
    user_id: str
    session_id: str


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "agent": root_agent.name}


async def _get_or_create_session(runner: InMemoryRunner, user_id: str, session_id: str | None) -> Any:
    app_name = runner.app_name
    ss = runner.session_service
    if session_id:
        existing = await ss.get_session(
            app_name=app_name, user_id=user_id, session_id=session_id
        )
        if existing is not None:
            return existing
    return await ss.create_session(
        app_name=app_name,
        user_id=user_id,
        session_id=session_id,
    )


async def _run_turn(runner: InMemoryRunner, user_id: str, session_id: str, text: str) -> str:
    content = UserContent(parts=[Part(text=text)])
    reply = ""
    async for event in runner.run_async(
        user_id=user_id,
        session_id=session_id,
        new_message=content,
    ):
        if event.content and event.content.parts:
            part0 = event.content.parts[0]
            if getattr(part0, "text", None):
                reply = part0.text
    return reply


@app.post("/api/v1/chat", response_model=ChatResponse)
async def chat(body: ChatRequest) -> ChatResponse:
    runner: InMemoryRunner = app.state.runner
    try:
        session = await _get_or_create_session(runner, body.user_id, body.session_id)
    except Exception as e:
        logger.exception("Session error")
        raise HTTPException(status_code=400, detail=str(e)) from e

    try:
        reply = await _run_turn(
            runner, session.user_id, session.id, body.message.strip()
        )
    except Exception as e:
        logger.exception("Agent run failed")
        raise HTTPException(status_code=500, detail=str(e)) from e

    if not reply:
        reply = "(No text response; check logs and agent configuration.)"

    return ChatResponse(
        reply=reply,
        status="ok",
        user_id=session.user_id,
        session_id=session.id,
    )


def main() -> None:
    host = os.getenv("ROOT_AGENT_API_HOST", "0.0.0.0")
    port = int(os.getenv("ROOT_AGENT_API_PORT", "8100"))
    logger.info("Root agent REST API: http://%s:%s", host, port)
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main()

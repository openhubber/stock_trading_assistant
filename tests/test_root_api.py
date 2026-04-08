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

"""Integration-style tests for root agent REST API (uses Starlette TestClient)."""

import dotenv
import pytest
from starlette.testclient import TestClient


@pytest.fixture(scope="session", autouse=True)
def load_env():
    dotenv.load_dotenv()


@pytest.fixture()
def client():
    """Lifespan runs: InMemoryRunner + root_agent (needs GCP / model access for /chat)."""
    from stock_trading_assistant.root_api.app import app

    with TestClient(app) as tc:
        yield tc


def test_health(client: TestClient) -> None:
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["agent"] == "financial_coordinator"


@pytest.mark.skipif(
    __import__("os").environ.get("ROOT_API_TEST_CHAT", "") != "1",
    reason="Set ROOT_API_TEST_CHAT=1 to run live agent chat (needs GCP / model access).",
)
def test_chat_smoke(client: TestClient) -> None:
    """Calls the real agent; may be slow and requires credentials."""
    r = client.post(
        "/api/v1/chat",
        json={"message": "Reply with exactly: OK", "user_id": "pytest_root_api"},
    )
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["status"] == "ok"
    assert "session_id" in data
    assert len(data["reply"]) > 0

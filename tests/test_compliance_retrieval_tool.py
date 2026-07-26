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

"""Unit tests for the compliance retrieval ADK tool."""

from typing import Any

import pytest

from stock_trading_assistant.tools.compliance import retrieval_tool


def _match(rule_id: str, score: float) -> dict[str, Any]:
    return {
        "chunk_id": f"{rule_id}:0",
        "rule_id": rule_id,
        "source_file": f"{rule_id}.md",
        "text": f"text for {rule_id}",
        "score": score,
    }


def test_retrieve_formats_context_for_prompts(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    def fake_search(query: str, top_k: int = 6) -> list[dict[str, Any]]:
        captured.update(query=query, top_k=top_k)
        return [_match("SEC-1", 0.9312), _match("SEC-2", 0.5)]

    monkeypatch.setattr(retrieval_tool, "search_policy_chunks", fake_search)

    result = retrieval_tool.retrieve_compliance_policy_context("risk disclosure", top_k=2)

    assert captured == {"query": "risk disclosure", "top_k": 2}
    assert "error" not in result
    assert len(result["chunks"]) == 2
    assert "[rule_id=SEC-1 source=SEC-1.md score=0.9312]" in result["formatted_context"]
    assert "text for SEC-2" in result["formatted_context"]
    assert result["formatted_context"].count("---") == 1


def test_retrieve_reports_missing_index(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(retrieval_tool, "search_policy_chunks", lambda *a, **k: [])

    result = retrieval_tool.retrieve_compliance_policy_context("anything")

    assert result["chunks"] == []
    assert result["formatted_context"] == ""
    assert "No policy index found" in result["error"]
    assert str(retrieval_tool.VECTOR_INDEX_PATH) in result["error"]


def test_retrieve_returns_error_payload_on_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def boom(*_args: object, **_kwargs: object) -> list[dict[str, Any]]:
        raise RuntimeError("vertex unavailable")

    monkeypatch.setattr(retrieval_tool, "search_policy_chunks", boom)

    result = retrieval_tool.retrieve_compliance_policy_context("anything")

    assert result == {"error": "vertex unavailable", "chunks": [], "formatted_context": ""}

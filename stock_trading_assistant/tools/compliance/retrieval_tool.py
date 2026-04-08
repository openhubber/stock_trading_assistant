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

"""ADK tool: semantic search over ingested compliance policy chunks."""

from __future__ import annotations

import logging

from .paths import VECTOR_INDEX_PATH
from .store import search_policy_chunks

logger = logging.getLogger(__name__)


def retrieve_compliance_policy_context(
    search_query: str,
    top_k: int = 6,
) -> dict:
    """Retrieve the most relevant policy excerpts for a natural-language query.

    Call this multiple times with focused queries (e.g. \"risk disclosure\",
    \"marketing claims\", \"conflicts of interest\") before judging compliance.

    Args:
        search_query: Question or keywords aligned with what to verify in the report.
        top_k: Number of chunks to return (default 6).

    Returns:
        Dict with ``chunks`` (list of dicts) and ``formatted_context`` (single string
        for prompts). If the vector index is missing, returns an error message.
    """
    try:
        matches = search_policy_chunks(search_query, top_k=top_k)
    except Exception as e:
        logger.exception("Compliance retrieval failed")
        return {
            "error": str(e),
            "chunks": [],
            "formatted_context": "",
        }

    if not matches:
        return {
            "error": (
                f"No policy index found or index is empty. Build it with: "
                f"python -m stock_trading_assistant.tools.compliance.ingest "
                f"(expects policies under data/policies and writes {VECTOR_INDEX_PATH})."
            ),
            "chunks": [],
            "formatted_context": "",
        }

    lines: list[str] = []
    for m in matches:
        lines.append(
            f"[rule_id={m['rule_id']} source={m['source_file']} score={m['score']:.4f}]\n"
            f"{m['text']}\n"
        )
    formatted = "\n---\n".join(lines)
    return {
        "chunks": matches,
        "formatted_context": formatted,
    }

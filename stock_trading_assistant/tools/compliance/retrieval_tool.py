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

from .store import EmbeddingError, PolicyIndexError, search_policy_chunks

logger = logging.getLogger(__name__)

# Error kinds returned alongside ``error`` so HTTP callers can map failures.
ERROR_INDEX_UNAVAILABLE = "index_unavailable"
ERROR_EMBEDDING_FAILED = "embedding_failed"
ERROR_RETRIEVAL_FAILED = "retrieval_failed"


def _error(message: str, error_type: str) -> dict:
    return {
        "error": message,
        "error_type": error_type,
        "chunks": [],
        "formatted_context": "",
    }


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
        for prompts). On failure, ``error`` and ``error_type`` (one of
        ``index_unavailable``, ``embedding_failed``, ``retrieval_failed``) are set.
    """
    if not search_query.strip():
        return _error("search_query must not be empty.", ERROR_RETRIEVAL_FAILED)

    try:
        matches = search_policy_chunks(search_query, top_k=top_k)
    except PolicyIndexError as e:
        logger.error("Compliance index unavailable: %s", e)
        return _error(str(e), ERROR_INDEX_UNAVAILABLE)
    except EmbeddingError as e:
        logger.exception("Compliance query embedding failed")
        return _error(str(e), ERROR_EMBEDDING_FAILED)
    except Exception as e:
        logger.exception("Compliance retrieval failed")
        return _error(f"Compliance retrieval failed: {e}", ERROR_RETRIEVAL_FAILED)

    if not matches:
        logger.warning("Compliance search returned no matches for %r", search_query)
        return {
            "chunks": [],
            "formatted_context": "",
            "warning": f"No policy chunks matched the query {search_query!r}.",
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

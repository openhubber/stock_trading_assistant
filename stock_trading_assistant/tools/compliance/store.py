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

"""Chunk policies, embed with Vertex AI, persist JSON index, and similarity search."""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .paths import POLICIES_DIR, VECTOR_INDEX_PATH

logger = logging.getLogger(__name__)

_DEFAULT_CHUNK = 900
_DEFAULT_OVERLAP = 120
# Legacy TextEmbeddingModel.from_pretrained() expects Gecko-style ids (e.g. textembedding-gecko@003).
# Names like "text-embedding-004" use a different API and return 404 for this client.
_EMBED_MODEL = os.getenv("COMPLIANCE_EMBEDDING_MODEL", "text-embedding-005")


def _embedding_location() -> str:
    """Vertex embeddings require a regional endpoint; ``global`` is invalid for many models."""
    override = os.getenv("COMPLIANCE_EMBEDDING_LOCATION", "").strip()
    if override:
        return override
    loc = os.getenv("GOOGLE_CLOUD_LOCATION", "us-central1").strip()
    if loc.lower() in ("global", ""):
        return "us-central1"
    return loc


def _rule_id_from_filename(name: str) -> str:
    stem = Path(name).stem
    m = re.match(r"^([A-Z]+-[\d.]+)", stem, re.IGNORECASE)
    if m:
        return m.group(1).upper()
    return stem[:64]


def _chunk_text(text: str, max_chars: int = _DEFAULT_CHUNK, overlap: int = _DEFAULT_OVERLAP) -> list[str]:
    text = text.strip()
    if not text:
        return []
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(0, end - overlap)
    return chunks


class PolicyIndexError(RuntimeError):
    """Raised when the compliance vector index is missing or unusable."""


class EmbeddingError(RuntimeError):
    """Raised when Vertex AI embedding fails."""


def _get_embedding_model():
    import vertexai
    from vertexai.language_models import TextEmbeddingModel

    project = os.getenv("GOOGLE_CLOUD_PROJECT")
    location = _embedding_location()
    if project:
        vertexai.init(project=project, location=location)
    else:
        vertexai.init(location=location)
    return TextEmbeddingModel.from_pretrained(_EMBED_MODEL)


def _embed_batch(texts: list[str]) -> list[list[float]]:
    try:
        model = _get_embedding_model()
    except Exception as e:
        raise EmbeddingError(
            f"Could not initialize Vertex AI embedding model {_EMBED_MODEL!r} "
            f"in {_embedding_location()!r}: {e}. Check GOOGLE_CLOUD_PROJECT and credentials."
        ) from e

    out: list[list[float]] = []
    batch = 32
    for i in range(0, len(texts), batch):
        part = texts[i : i + batch]
        try:
            embs = model.get_embeddings(part)
        except Exception as e:
            raise EmbeddingError(
                f"Embedding request failed for chunk {i}-{i + len(part)} "
                f"with {_EMBED_MODEL!r}: {e}"
            ) from e
        for e_ in embs:
            vals = e_.values
            out.append(list(vals) if not isinstance(vals, list) else vals)
    if len(out) != len(texts):
        raise EmbeddingError(
            f"Embedding model returned {len(out)} vectors for {len(texts)} inputs."
        )
    return out


@dataclass
class PolicyChunk:
    chunk_id: str
    rule_id: str
    source_file: str
    text: str
    embedding: list[float]


def build_index_from_policies(
    policies_dir: Path | None = None,
    index_path: Path | None = None,
) -> dict[str, Any]:
    """Read ``*.md`` / ``*.txt`` under policies_dir, chunk, embed, write JSON index."""
    policies_dir = policies_dir or POLICIES_DIR
    index_path = index_path or VECTOR_INDEX_PATH
    policies_dir = Path(policies_dir)
    index_path = Path(index_path)

    all_chunks: list[PolicyChunk] = []
    files = sorted(
        list(policies_dir.rglob("*.md")) + list(policies_dir.rglob("*.txt"))
    )
    if not files:
        raise FileNotFoundError(
            f"No .md or .txt policies under {policies_dir}. Add files or see policies/README.md."
        )

    for path in files:
        rel = path.relative_to(policies_dir)
        rule_id = _rule_id_from_filename(str(rel))
        raw = path.read_text(encoding="utf-8", errors="replace")
        for i, piece in enumerate(_chunk_text(raw)):
            cid = f"{rel}:{i}"
            all_chunks.append(
                PolicyChunk(
                    chunk_id=cid,
                    rule_id=rule_id,
                    source_file=str(rel),
                    text=piece,
                    embedding=[],  # filled after batch embed
                )
            )

    if not all_chunks:
        raise ValueError(
            f"Policy files under {policies_dir} produced no text chunks "
            f"({len(files)} file(s) read); refusing to write an empty index."
        )

    texts = [c.text for c in all_chunks]
    logger.info("Embedding %d policy chunks with %s", len(texts), _EMBED_MODEL)
    vectors = _embed_batch(texts)
    for c, v in zip(all_chunks, vectors, strict=True):
        c.embedding = v

    payload = {
        "embedding_model": _EMBED_MODEL,
        "chunks": [
            {
                "chunk_id": c.chunk_id,
                "rule_id": c.rule_id,
                "source_file": c.source_file,
                "text": c.text,
                "embedding": c.embedding,
            }
            for c in all_chunks
        ],
    }
    index_path.parent.mkdir(parents=True, exist_ok=True)
    index_path.write_text(json.dumps(payload), encoding="utf-8")
    logger.info("Wrote vector index to %s", index_path)
    return payload


def load_index(index_path: Path | None = None) -> dict[str, Any] | None:
    """Load the JSON index, or return None when it has not been built yet.

    Raises:
        PolicyIndexError: The file exists but cannot be parsed.
    """
    index_path = Path(index_path or VECTOR_INDEX_PATH)
    if not index_path.is_file():
        return None
    try:
        return json.loads(index_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as e:
        raise PolicyIndexError(
            f"Compliance vector index at {index_path} is unreadable ({e}). "
            "Rebuild it with: python -m stock_trading_assistant.tools.compliance.ingest"
        ) from e


def search_policy_chunks(
    query: str,
    top_k: int = 6,
    index_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Return top-k chunks with text and metadata for RAG.

    Raises:
        PolicyIndexError: The index is missing, empty, or inconsistent.
        EmbeddingError: The query could not be embedded.
    """
    data = load_index(index_path)
    if not data or not data.get("chunks"):
        raise PolicyIndexError(
            f"No policy index found or index is empty at "
            f"{Path(index_path or VECTOR_INDEX_PATH)}. Build it with: "
            "python -m stock_trading_assistant.tools.compliance.ingest "
            f"(expects policies under {POLICIES_DIR})."
        )

    chunks = data["chunks"]
    index_model = data.get("embedding_model")
    if index_model and index_model != _EMBED_MODEL:
        logger.warning(
            "Index was built with embedding model %s but %s is configured; "
            "similarity scores may be meaningless. Re-run ingest.",
            index_model,
            _EMBED_MODEL,
        )

    try:
        matrix = np.array([c["embedding"] for c in chunks], dtype=np.float64)
    except (KeyError, TypeError, ValueError) as e:
        raise PolicyIndexError(
            f"Compliance index contains malformed embeddings ({e}). Re-run ingest."
        ) from e
    if matrix.ndim != 2:
        raise PolicyIndexError(
            "Compliance index embeddings have inconsistent dimensions. Re-run ingest."
        )
    norms = np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-9
    matrix = matrix / norms

    q_emb = _embed_batch([query])[0]
    q = np.array(q_emb, dtype=np.float64)
    if q.shape[0] != matrix.shape[1]:
        raise PolicyIndexError(
            f"Query embedding dimension {q.shape[0]} does not match indexed "
            f"dimension {matrix.shape[1]}. Re-run ingest with {_EMBED_MODEL!r}."
        )
    q = q / (np.linalg.norm(q) + 1e-9)
    sims = matrix @ q
    idx = np.argsort(-sims)[:top_k]

    out: list[dict[str, Any]] = []
    for i in idx:
        c = chunks[int(i)]
        out.append(
            {
                "chunk_id": c["chunk_id"],
                "rule_id": c["rule_id"],
                "source_file": c["source_file"],
                "text": c["text"],
                "score": float(sims[int(i)]),
            }
        )
    return out

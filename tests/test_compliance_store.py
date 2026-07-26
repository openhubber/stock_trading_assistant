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

"""Unit tests for the compliance policy chunk store (no Vertex AI calls)."""

import json
from pathlib import Path

import pytest

from stock_trading_assistant.tools.compliance import store


def test_embedding_location_prefers_explicit_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("COMPLIANCE_EMBEDDING_LOCATION", " europe-west4 ")
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "us-east1")
    assert store._embedding_location() == "europe-west4"


@pytest.mark.parametrize(
    ("cloud_location", "expected"),
    [("us-east1", "us-east1"), ("global", "us-central1"), ("", "us-central1")],
)
def test_embedding_location_falls_back_to_regional_endpoint(
    monkeypatch: pytest.MonkeyPatch, cloud_location: str, expected: str
) -> None:
    monkeypatch.delenv("COMPLIANCE_EMBEDDING_LOCATION", raising=False)
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", cloud_location)
    assert store._embedding_location() == expected


def test_embedding_location_defaults_without_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("COMPLIANCE_EMBEDDING_LOCATION", raising=False)
    monkeypatch.delenv("GOOGLE_CLOUD_LOCATION", raising=False)
    assert store._embedding_location() == "us-central1"


@pytest.mark.parametrize(
    ("filename", "expected"),
    [
        ("SEC-5.2_risk_disclosure.md", "SEC-5.2"),
        ("finra-2210.1_marketing.txt", "FINRA-2210.1"),
        ("policies/notes.txt", "notes"),
    ],
)
def test_rule_id_from_filename(filename: str, expected: str) -> None:
    assert store._rule_id_from_filename(filename) == expected


def test_rule_id_from_filename_truncates_long_stems() -> None:
    assert len(store._rule_id_from_filename("x" * 200 + ".txt")) == 64


def test_chunk_text_overlaps_and_covers_whole_text() -> None:
    text = "".join(str(i % 10) for i in range(250))
    chunks = store._chunk_text(text, max_chars=100, overlap=20)

    assert len(chunks) == 3
    assert all(len(c) <= 100 for c in chunks)
    # Consecutive chunks overlap by `overlap` characters.
    assert chunks[1].startswith(chunks[0][-20:])
    assert chunks[-1].endswith(text[-10:])


def test_chunk_text_single_chunk_and_empty_input() -> None:
    assert store._chunk_text("  short text  ", max_chars=100) == ["short text"]
    assert store._chunk_text("   ") == []


def _write_policies(root: Path) -> None:
    (root / "sub").mkdir(parents=True)
    (root / "SEC-5.2_disclosure.md").write_text("risk disclosure rule", encoding="utf-8")
    (root / "sub" / "misc.txt").write_text("marketing claims rule", encoding="utf-8")
    (root / "ignored.pdf").write_bytes(b"%PDF-1.4")


def test_build_index_from_policies_writes_chunks_and_metadata(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    policies = tmp_path / "policies"
    _write_policies(policies)
    index_path = tmp_path / "nested" / "index.json"

    monkeypatch.setattr(
        store, "_embed_batch", lambda texts: [[float(i), 1.0] for i, _ in enumerate(texts)]
    )

    payload = store.build_index_from_policies(policies, index_path)

    assert payload["embedding_model"] == store._EMBED_MODEL
    assert [c["rule_id"] for c in payload["chunks"]] == ["SEC-5.2", "misc"]
    assert [c["chunk_id"] for c in payload["chunks"]] == [
        "SEC-5.2_disclosure.md:0",
        "sub/misc.txt:0",
    ]
    assert payload["chunks"][1]["embedding"] == [1.0, 1.0]
    assert json.loads(index_path.read_text(encoding="utf-8")) == payload


def test_build_index_from_policies_requires_policy_files(tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError, match="No .md or .txt policies"):
        store.build_index_from_policies(empty, tmp_path / "index.json")


def test_load_index_returns_none_when_missing(tmp_path: Path) -> None:
    assert store.load_index(tmp_path / "absent.json") is None


def test_load_index_reads_json(tmp_path: Path) -> None:
    path = tmp_path / "index.json"
    path.write_text(json.dumps({"chunks": []}), encoding="utf-8")
    assert store.load_index(path) == {"chunks": []}


def _index_file(tmp_path: Path) -> Path:
    path = tmp_path / "index.json"
    path.write_text(
        json.dumps(
            {
                "embedding_model": "stub",
                "chunks": [
                    {
                        "chunk_id": "a:0",
                        "rule_id": "SEC-1",
                        "source_file": "a.md",
                        "text": "alpha",
                        "embedding": [1.0, 0.0],
                    },
                    {
                        "chunk_id": "b:0",
                        "rule_id": "SEC-2",
                        "source_file": "b.md",
                        "text": "beta",
                        "embedding": [0.0, 1.0],
                    },
                    {
                        "chunk_id": "c:0",
                        "rule_id": "SEC-3",
                        "source_file": "c.md",
                        "text": "gamma",
                        "embedding": [0.9, 0.1],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    return path


def test_search_policy_chunks_ranks_by_cosine_similarity(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(store, "_embed_batch", lambda texts: [[1.0, 0.0]])

    results = store.search_policy_chunks("alpha?", top_k=2, index_path=_index_file(tmp_path))

    assert [r["rule_id"] for r in results] == ["SEC-1", "SEC-3"]
    assert results[0]["score"] == pytest.approx(1.0, abs=1e-6)
    assert results[0]["score"] >= results[1]["score"]
    assert set(results[0]) == {"chunk_id", "rule_id", "source_file", "text", "score"}


def test_search_policy_chunks_caps_top_k_at_chunk_count(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(store, "_embed_batch", lambda texts: [[0.0, 1.0]])
    results = store.search_policy_chunks("beta?", top_k=50, index_path=_index_file(tmp_path))
    assert len(results) == 3


def test_search_policy_chunks_returns_empty_without_index(tmp_path: Path) -> None:
    assert store.search_policy_chunks("anything", index_path=tmp_path / "none.json") == []


def test_search_policy_chunks_returns_empty_for_empty_index(tmp_path: Path) -> None:
    path = tmp_path / "index.json"
    path.write_text(json.dumps({"chunks": []}), encoding="utf-8")
    assert store.search_policy_chunks("anything", index_path=path) == []


def test_embed_batch_chunks_requests_in_batches_of_32(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    batch_sizes: list[int] = []

    class _Embedding:
        def __init__(self, values: list[float]) -> None:
            self.values = values

    class _Model:
        def get_embeddings(self, texts: list[str]) -> list[_Embedding]:
            batch_sizes.append(len(texts))
            return [_Embedding([float(len(t))]) for t in texts]

    monkeypatch.setattr(store, "_get_embedding_model", lambda: _Model())

    vectors = store._embed_batch(["a"] * 70)

    assert batch_sizes == [32, 32, 6]
    assert len(vectors) == 70
    assert vectors[0] == [1.0]

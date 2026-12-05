from __future__ import annotations

import pytest
from langchain_core.documents import Document

import mcp_server


def _tool():
    return getattr(mcp_server.search_chunks, "fn", mcp_server.search_chunks)


class FakeEmb:
    def embed_query(self, q):
        return [0.0]


class FakeIndex:
    ntotal = 3


class FakeStore:
    index = FakeIndex()

    def similarity_search_with_score_by_vector(self, vec, k):
        return [(_doc("a.md", "vec a " * 400), 0.1), (_doc("b.md", "vec b"), 0.2)][:k]


class FakeBM25:
    def search(self, q, k):
        return [(_doc("a.md", "kw a"), 3.0), (_doc("b.md", "kw b"), 2.0)][:k]


def _doc(src, text):
    return Document(page_content=text, metadata={"source_file": src, "chunk_id": src + text[:3]})


@pytest.fixture
def patched(monkeypatch):
    monkeypatch.setattr(
        mcp_server.retriever_manager,
        "snapshot_with_bm25",
        lambda: ("g1", FakeStore(), FakeBM25()),
    )
    monkeypatch.setattr(mcp_server, "embeddings", FakeEmb())


def test_keyword_mode_no_embedding(patched, monkeypatch):
    class Boom:
        def embed_query(self, q):
            raise AssertionError("embedding não deve ser chamado")

    monkeypatch.setattr(mcp_server, "embeddings", Boom())
    out = _tool()("x", mode="keyword")
    assert out["count"] == 2
    assert out["chunks"][0]["scores"]["bm25_score"] == 3.0


def test_vector_mode_truncates_and_filters(patched):
    out = _tool()("x", mode="vector", max_chars=50)
    assert out["chunks"][0]["truncated"] is True
    assert len(out["chunks"][0]["text"]) == 50
    out = _tool()("x", mode="vector", source="b.md")
    assert [c["source"] for c in out["chunks"]] == ["b.md"]


def test_invalid_mode(patched):
    with pytest.raises(ValueError):
        _tool()("x", mode="nope")


def test_empty_index(monkeypatch):
    class Empty:
        class index:
            ntotal = 0

    monkeypatch.setattr(
        mcp_server.retriever_manager, "snapshot_with_bm25", lambda: ("g", Empty(), None)
    )
    assert _tool()("x")["count"] == 0

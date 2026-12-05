"""Offline unit tests for app/retriever.py (BM25 scoring, RRF hybrid search, generations)."""

from __future__ import annotations

from dataclasses import dataclass, field
import importlib
import json
from pathlib import Path
import sys
import types

import pytest


@dataclass
class _StubDocument:
    page_content: str
    metadata: dict = field(default_factory=dict)

    def model_copy(self, update: dict | None = None):
        meta = dict(self.metadata)
        if update and "metadata" in update:
            meta = dict(update["metadata"])
        return _StubDocument(page_content=self.page_content, metadata=meta)


def _load_retriever(monkeypatch):
    optional_stubs = {
        "langchain_community": {},
        "langchain_community.vectorstores": {"FAISS": type("FAISS", (), {})},
        "langchain_core": {},
        "langchain_core.documents": {"Document": _StubDocument},
        "langchain_cloudflare": {
            "ChatCloudflareWorkersAI": type("ChatCloudflareWorkersAI", (), {})
        },
        "langchain_nvidia_ai_endpoints": {
            "NVIDIAEmbeddings": type("NVIDIAEmbeddings", (), {})
        },
        "dotenv": {"load_dotenv": lambda *a, **kw: False},
    }
    for name, attrs in optional_stubs.items():
        if name in sys.modules:
            continue
        try:
            importlib.import_module(name)
        except ModuleNotFoundError:
            mod = types.ModuleType(name)
            for k, v in attrs.items():
                setattr(mod, k, v)
            monkeypatch.setitem(sys.modules, name, mod)

    import app.config as config_mod
    import app.retriever as retriever_mod

    return config_mod, retriever_mod


class _FakeDocstore:
    def __init__(self, docs: dict[str, object]):
        self._dict = dict(docs)

    def search(self, doc_id: str):
        return self._dict[doc_id]


class _FakeVectorStore:
    def __init__(self, docs: dict[str, object], vector_results: list[tuple[object, float]]):
        self.docstore = _FakeDocstore(docs)
        self.index_to_docstore_id = {i: doc_id for i, doc_id in enumerate(docs)}
        self.index = types.SimpleNamespace(ntotal=len(docs))
        self._vector_results = list(vector_results)
        self.vec_calls: list[tuple] = []

    def similarity_search_with_score_by_vector(self, embedding, k: int = 10):
        self.vec_calls.append(("vector", embedding, k))
        return self._vector_results[:k]

    def similarity_search_with_score(self, query: str, k: int = 10):
        self.vec_calls.append(("query", query, k))
        return self._vector_results[:k]


def test_tokenize_strips_accents_expands_snake_case_and_keeps_digits(monkeypatch):
    _, retriever_mod = _load_retriever(monkeypatch)
    tokens = retriever_mod.tokenize(
        "Configuração de hybrid_search_k = 5 para RAG v2!",
        stopwords=retriever_mod._PT_STOPWORDS,
    )
    assert "configuracao" in tokens
    assert "hybrid_search_k" in tokens
    assert "hybrid" in tokens
    assert "search" in tokens
    assert "5" in tokens
    assert "v2" in tokens
    assert "de" not in tokens
    assert "para" not in tokens


def test_bm25_ranks_rare_terms_higher_and_normalizes_document_length(monkeypatch):
    _, retriever_mod = _load_retriever(monkeypatch)
    Doc = retriever_mod.Document

    docs = [
        Doc(page_content="docker compose deploy guide", metadata={"chunk_id": "d1"}),
        Doc(
            page_content="docker compose deploy guide " + ("filler " * 60),
            metadata={"chunk_id": "d2"},
        ),
        Doc(
            page_content="kubernetes helm chart deployment",
            metadata={"chunk_id": "d3"},
        ),
        Doc(
            page_content="docker docker faiss_index_snapshot unique_token_xyz",
            metadata={"chunk_id": "d4"},
        ),
    ]
    bm25 = retriever_mod.BM25Index(docs, stopwords=frozenset())

    # Shorter document d1 outranks padded d2 for the exact same query terms.
    res = bm25.search("docker compose deploy", k=4)
    ids = [d.metadata["chunk_id"] for d, _ in res]
    assert ids[0] == "d1"
    assert ids.index("d1") < ids.index("d2")
    assert "d3" not in ids  # zero term overlap -> excluded

    # Rare term boosts d4 to the top.
    rare_res = bm25.search("unique_token_xyz", k=2)
    assert [d.metadata["chunk_id"] for d, _ in rare_res] == ["d4"]

    # Boundary cases: empty query, k <= 0, empty index.
    assert bm25.search("", k=5) == []
    assert bm25.search("docker", k=0) == []
    assert retriever_mod.BM25Index([]).search("docker", k=5) == []


def test_hybrid_search_rrf_combines_vector_and_bm25_ranks_and_tiebreaks(monkeypatch):
    _, retriever_mod = _load_retriever(monkeypatch)
    Doc = retriever_mod.Document

    d_vec_only = Doc(
        page_content="vector semantic proximity only",
        metadata={"chunk_id": "vec_only", "source_file": "a.md"},
    )
    d_both = Doc(
        page_content="exact_keyword_match appears in both lists",
        metadata={"chunk_id": "both", "source_file": "b.md"},
    )
    d_bm25_only = Doc(
        page_content="exact_keyword_match exact_keyword_match lexical top",
        metadata={"chunk_id": "bm25_only", "source_file": "c.md"},
    )

    # Vector ranks: 1st = vec_only (dist 0.1), 2nd = both (dist 0.25)
    # BM25 ranks:   1st = bm25_only,           2nd = both
    # With rrf_k=60:
    #   both     = 1/(60+2) + 1/(60+2) = 2/62 ≈ 0.032258  (RANK 1!)
    #   vec_only = 1/(60+1)            = 1/61 ≈ 0.016393  (tie with bm25_only, wins via vector_distance 0.1 < inf)
    #   bm25_only= 1/(60+1)            = 1/61 ≈ 0.016393  (RANK 3)
    store = _FakeVectorStore(
        docs={"vec_only": d_vec_only, "both": d_both, "bm25_only": d_bm25_only},
        vector_results=[(d_vec_only, 0.10), (d_both, 0.25)],
    )
    bm25 = retriever_mod.BM25Index(
        [d_vec_only, d_both, d_bm25_only], stopwords=frozenset()
    )
    retriever = retriever_mod.VersionedRetriever(embeddings=object())

    fused = retriever.hybrid_search(
        "exact_keyword_match",
        query_embedding=[0.1, 0.2],
        k=3,
        rrf_k=60,
        store=store,
        bm25=bm25,
    )
    assert [doc.metadata["chunk_id"] for doc, _ in fused] == [
        "both",
        "vec_only",
        "bm25_only",
    ]
    assert fused[0][1] == pytest.approx(2.0 / 62.0)
    assert fused[0][0].metadata["rrf_score"] == round(2.0 / 62.0, 6)
    assert fused[0][0].metadata["vector_distance"] == 0.25
    assert fused[0][0].metadata["bm25_score"] is not None

    assert fused[1][0].metadata["vector_distance"] == 0.1
    assert fused[1][0].metadata["bm25_score"] is None

    assert fused[2][0].metadata["vector_distance"] is None
    assert fused[2][0].metadata["bm25_score"] is not None

    # Original documents were not mutated.
    assert "rrf_score" not in d_both.metadata

    # Respects k truncation and empty store handling.
    top1 = retriever.hybrid_search(
        "exact_keyword_match", query_embedding=[0.1, 0.2], k=1, rrf_k=60, store=store, bm25=bm25
    )
    assert len(top1) == 1
    empty_store = _FakeVectorStore({}, [])
    assert retriever.hybrid_search("anything", store=empty_store) == []


def test_versioned_retriever_resolve_and_generation_loading(tmp_path, monkeypatch):
    _, retriever_mod = _load_retriever(monkeypatch)
    Doc = retriever_mod.Document
    index_dir = tmp_path / "faiss_index"
    index_dir.mkdir()

    retriever = retriever_mod.VersionedRetriever(directory=index_dir, embeddings=object())
    assert retriever.current_version() is None
    assert retriever.snapshot_with_bm25() == (None, None, None)

    # Incomplete legacy files raise RuntimeError.
    (index_dir / "index.faiss").write_bytes(b"only-faiss")
    with pytest.raises(RuntimeError, match="Índice legado incompleto"):
        retriever._resolve()
    (index_dir / "index.pkl").write_bytes(b"pkl")
    assert retriever._resolve() == ("legacy", index_dir)

    # CURRENT takes precedence over legacy files.
    gen_dir = index_dir / "generations" / "gen-a"
    gen_dir.mkdir(parents=True)
    (index_dir / "CURRENT").write_text("gen-a\n", encoding="utf-8")
    assert retriever._resolve() == ("gen-a", gen_dir)

    # Missing registry.json fails integrity check.
    with pytest.raises(RuntimeError, match="Registro ausente"):
        retriever._load_generation("gen-a", gen_dir)

    # Empty snapshot returns None when registry has zero chunks.
    (gen_dir / "registry.json").write_text("{}", encoding="utf-8")
    (gen_dir / "empty.json").write_text('{"empty": true}', encoding="utf-8")
    assert retriever._load_generation("gen-a", gen_dir) is None

    # Inconsistent empty snapshot (registry claims chunks > 0) raises ValueError.
    (gen_dir / "registry.json").write_text(
        json.dumps({"docs/a.md": {"hash": "h", "num_chunks": 1}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Snapshot vazio inconsistente"):
        retriever._load_generation("gen-a", gen_dir)

    # Non-empty generation with vector count mismatch raises ValueError.
    (gen_dir / "empty.json").unlink()
    doc1 = Doc(page_content="alpha beta", metadata={"chunk_id": "docs/a.md::0"})
    store_two = _FakeVectorStore({"1": doc1, "2": doc1}, [])
    monkeypatch.setattr(retriever_mod, "load_faiss", lambda folder, emb: store_two)
    with pytest.raises(ValueError, match="Contagem divergente"):
        retriever._load_generation("gen-a", gen_dir)

    # Matching count loads cleanly, caches in memory, and reloads when CURRENT changes.
    (gen_dir / "registry.json").write_text(
        json.dumps({"docs/a.md": {"hash": "h", "num_chunks": 2}}),
        encoding="utf-8",
    )
    load_calls = {"n": 0}

    def counting_load(folder, emb):
        load_calls["n"] += 1
        return store_two

    monkeypatch.setattr(retriever_mod, "load_faiss", counting_load)
    ver, st, bm = retriever.snapshot_with_bm25()
    assert ver == "gen-a" and st is store_two and bm is not None
    assert load_calls["n"] == 1

    # Second call reuses cached snapshot without reloading.
    ver2, st2 = retriever.snapshot()
    assert ver2 == "gen-a" and st2 is store_two and load_calls["n"] == 1

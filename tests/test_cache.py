"""Offline unit tests for app/cache.py (TTL, invalidation, batch/interval flush, sync)."""

from __future__ import annotations

from dataclasses import dataclass, field
import importlib
import json
import math
from pathlib import Path
import pickle
import sys
import types

import pytest


@dataclass
class _StubDoc:
    page_content: str
    metadata: dict = field(default_factory=dict)


class _StubDocstore:
    def __init__(self, docs: dict[str, _StubDoc]):
        self._dict = dict(docs)

    def search(self, doc_id: str):
        return self._dict[doc_id]


class _StubIndex:
    def __init__(self, store: "_StubFAISS"):
        self._store = store

    @property
    def ntotal(self) -> int:
        return len(self._store.docstore._dict)


class _StubFAISS:
    """Minimal FAISS double with Euclidean (L2) search and atomic disk persistence."""

    def __init__(
        self,
        docs: dict[str, _StubDoc] | None = None,
        vectors: dict[str, list[float]] | None = None,
    ):
        self.docstore = _StubDocstore(docs or {})
        self._vectors: dict[str, list[float]] = dict(vectors or {})
        self._rebuild_mapping()
        self.index = _StubIndex(self)

    def _rebuild_mapping(self) -> None:
        self.index_to_docstore_id = {
            i: doc_id for i, doc_id in enumerate(self.docstore._dict)
        }

    @classmethod
    def from_embeddings(cls, text_embeddings, embedding, metadatas=None, ids=None):
        store = cls()
        store.add_embeddings(text_embeddings=text_embeddings, metadatas=metadatas, ids=ids)
        return store

    def add_embeddings(self, text_embeddings, metadatas=None, ids=None):
        metadatas = metadatas or [{} for _ in text_embeddings]
        ids = ids or [f"id-{i}" for i in range(len(text_embeddings))]
        for doc_id, (text, vec), meta in zip(ids, text_embeddings, metadatas):
            self.docstore._dict[doc_id] = _StubDoc(page_content=text, metadata=dict(meta))
            self._vectors[doc_id] = [float(x) for x in vec]
        self._rebuild_mapping()

    def delete(self, ids: list[str]) -> None:
        for doc_id in ids:
            self.docstore._dict.pop(doc_id, None)
            self._vectors.pop(doc_id, None)
        self._rebuild_mapping()

    def similarity_search_with_score_by_vector(self, vector: list[float], k: int = 5):
        scored = []
        for doc_id, doc in self.docstore._dict.items():
            vec = self._vectors[doc_id]
            dist = math.sqrt(sum((a - b) ** 2 for a, b in zip(vector, vec)))
            scored.append((doc, dist))
        scored.sort(key=lambda pair: pair[1])
        return scored[:k]

    def save_local(self, folder: str) -> None:
        dest = Path(folder)
        dest.mkdir(parents=True, exist_ok=True)
        payload = {
            "docs": [
                (doc_id, doc.page_content, dict(doc.metadata), list(self._vectors[doc_id]))
                for doc_id, doc in self.docstore._dict.items()
            ]
        }
        (dest / "index.faiss").write_bytes(b"FAKECACHE")
        (dest / "index.pkl").write_bytes(pickle.dumps(payload))

    @classmethod
    def load_local(
        cls,
        folder: str,
        embeddings,
        allow_dangerous_deserialization: bool = False,
    ) -> "_StubFAISS":
        raw = pickle.loads((Path(folder) / "index.pkl").read_bytes())
        docs = {}
        vectors = {}
        for doc_id, text, meta, vec in raw["docs"]:
            docs[doc_id] = _StubDoc(page_content=text, metadata=meta)
            vectors[doc_id] = vec
        return cls(docs=docs, vectors=vectors)


class _FakeEmbeddings:
    def __init__(self, table: dict[str, list[float]] | None = None):
        self.table = table or {}
        self.calls: list[str] = []

    def embed_query(self, text: str) -> list[float]:
        self.calls.append(text)
        if text in self.table:
            return self.table[text]
        return [float(len(text)), 0.0, 0.0]


def _load_cache(monkeypatch):
    optional_stubs = {
        "langchain_community": {},
        "langchain_community.vectorstores": {"FAISS": _StubFAISS},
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

    import app.cache as cache_mod
    import app.metrics as metrics_mod
    import app.storage as storage_mod

    monkeypatch.setattr(metrics_mod, "METRICS_ENABLED", False)
    monkeypatch.setattr(cache_mod, "FAISS", _StubFAISS)
    monkeypatch.setattr(storage_mod, "FAISS", _StubFAISS)
    return cache_mod


@pytest.fixture
def cache_env(tmp_path, monkeypatch):
    cache_mod = _load_cache(monkeypatch)
    cache_dir = tmp_path / "faiss_cache"
    lock_path = tmp_path / "cache.lock"
    monkeypatch.setattr(cache_mod, "CACHE_PATH", cache_dir)
    monkeypatch.setattr(cache_mod, "CACHE_LOCK_PATH", lock_path)
    emb = _FakeEmbeddings(
        {
            "what is pocket-rag?": [1.0, 0.0, 0.0],
            "explain pocket-rag": [1.2, 0.0, 0.0],  # dist 0.2 from first
            "completely different topic": [0.0, 5.0, 0.0],
        }
    )
    monkeypatch.setattr(cache_mod, "get_embeddings", lambda: emb)
    return cache_mod, cache_dir, emb


def test_store_and_retrieve_respects_distance_generation_and_language(cache_env):
    cache_mod, cache_dir, emb = cache_env
    cache = cache_mod.RAGSemanticCache(
        embeddings=emb,
        cache_dir=cache_dir,
        distance_threshold=0.5,
        ttl_seconds=3600,
        cleanup_interval=3600,
        flush_batch_size=10,
        flush_interval=3600,
    )

    cache.store_response(
        question="what is pocket-rag?",
        response="A compact hybrid RAG system.",
        sources_ids=["docs/readme.md::0"],
        generation="gen-1",
        source_files=["docs/readme.md"],
        language="en",
    )

    diag: dict = {}
    hit = cache.retrieve_cached_entry(
        "explain pocket-rag",
        generation="gen-1",
        language="en",
        diagnostics_out=diag,
    )
    assert hit is not None
    assert hit["response"] == "A compact hybrid RAG system."
    assert hit["sources"] == ["docs/readme.md"]
    assert hit["sources_ids"] == ["docs/readme.md::0"]
    assert hit["distance"] == pytest.approx(0.2, abs=1e-4)
    assert diag["entries"] == 1
    assert diag["nearest_question"] == "what is pocket-rag?"

    # Generation mismatch -> miss.
    assert (
        cache.retrieve_cached_entry("explain pocket-rag", generation="gen-2", language="en")
        is None
    )

    # Language mismatch -> miss.
    assert (
        cache.retrieve_cached_entry("explain pocket-rag", generation="gen-1", language="pt")
        is None
    )

    # Distance above threshold -> miss, diagnostics still report nearest valid entry.
    miss_diag: dict = {}
    assert (
        cache.retrieve_cached_entry(
            "completely different topic",
            generation="gen-1",
            language="en",
            diagnostics_out=miss_diag,
        )
        is None
    )
    assert miss_diag["nearest_distance"] is not None
    assert miss_diag["nearest_distance"] > 0.5


def test_ttl_expiration_and_cleanup_expired(cache_env, monkeypatch):
    cache_mod, cache_dir, emb = cache_env
    clock = {"wall": 1000.0, "mono": 500.0}
    monkeypatch.setattr(cache_mod.time, "time", lambda: clock["wall"])
    monkeypatch.setattr(cache_mod.time, "monotonic", lambda: clock["mono"])

    cache = cache_mod.RAGSemanticCache(
        embeddings=emb,
        cache_dir=cache_dir,
        distance_threshold=0.5,
        ttl_seconds=60,
        cleanup_interval=100,
        flush_batch_size=10,
        flush_interval=3600,
    )
    cache.last_cleanup = clock["mono"]
    cache.store_response(
        question="short lived",
        response="soon expired",
        sources_ids=["a::0"],
        generation="gen-1",
        query_embedding=[1.0, 0.0, 0.0],
        ttl_seconds=30,
    )
    cache.store_response(
        question="long lived",
        response="still fresh",
        sources_ids=["b::0"],
        generation="gen-1",
        query_embedding=[0.0, 1.0, 0.0],
        ttl_seconds=300,
    )
    assert cache.entry_count() == 2

    # Advance past 30s TTL but before 300s TTL.
    clock["wall"] += 45.0
    assert (
        cache.retrieve_cached_response(
            "short lived", generation="gen-1", query_embedding=[1.0, 0.0, 0.0]
        )
        is None
    )
    assert (
        cache.retrieve_cached_response(
            "long lived", generation="gen-1", query_embedding=[0.0, 1.0, 0.0]
        )
        == "still fresh"
    )

    # cleanup_expired removes only the expired entry.
    removed = cache.cleanup_expired()
    assert removed == 1
    assert cache.entry_count() == 1

    # maybe_cleanup obeys cleanup_interval.
    clock["wall"] += 400.0  # now second entry is also expired
    cache.last_cleanup = clock["mono"]
    clock["mono"] += 50.0  # < cleanup_interval (100)
    cache.maybe_cleanup()
    assert cache.entry_count() == 1

    clock["mono"] += 60.0  # total 110 >= cleanup_interval (100)
    cache.maybe_cleanup()
    assert cache.entry_count() == 0


def test_flush_by_batch_size_and_interval_persists_to_disk(cache_env, monkeypatch):
    cache_mod, cache_dir, emb = cache_env
    clock = {"wall": 1000.0, "mono": 100.0}
    monkeypatch.setattr(cache_mod.time, "time", lambda: clock["wall"])
    monkeypatch.setattr(cache_mod.time, "monotonic", lambda: clock["mono"])

    cache = cache_mod.RAGSemanticCache(
        embeddings=emb,
        cache_dir=cache_dir,
        flush_batch_size=2,
        flush_interval=30.0,
        cleanup_interval=3600,
    )
    # Clean cache flush is a no-op returning False.
    assert cache.flush() is False

    # First write is buffered in memory (dirty_count=1 < batch_size=2).
    cache.store_response("q1", "r1", ["s1"], "g1", query_embedding=[1.0, 0.0, 0.0])
    assert not (cache_dir / "index.faiss").exists()
    assert cache.maybe_flush() is False

    # Second write hits flush_batch_size=2 -> flushes automatically.
    cache.store_response("q2", "r2", ["s2"], "g1", query_embedding=[0.0, 1.0, 0.0])
    assert (cache_dir / "index.faiss").is_file()
    assert (cache_dir / "index.pkl").is_file()
    assert cache._dirty_count == 0

    # Third write stays buffered until flush_interval elapses, then maybe_flush persists.
    cache.store_response("q3", "r3", ["s3"], "g1", query_embedding=[0.0, 0.0, 1.0])
    assert cache._dirty_count == 1
    clock["mono"] += 35.0
    assert cache.maybe_flush() is True
    assert cache._dirty_count == 0

    # Fresh instance reading from disk sees all 3 persisted entries.
    reader = cache_mod.RAGSemanticCache(embeddings=emb, cache_dir=cache_dir)
    assert reader.entry_count() == 3


def test_selective_invalidation_and_clear_cache_sync_memory_and_disk(cache_env):
    cache_mod, cache_dir, emb = cache_env
    cache = cache_mod.RAGSemanticCache(
        embeddings=emb,
        cache_dir=cache_dir,
        flush_batch_size=1,
        cleanup_interval=3600,
    )
    cache.store_response("q1", "r1", ["docA::0", "docB::0"], "g1", query_embedding=[1.0, 0.0, 0.0])
    cache.store_response("q2", "r2", ["docC::0"], "g1", query_embedding=[0.0, 1.0, 0.0])
    assert cache.entry_count() == 2

    # Selective invalidation drops q1 (referencing docA::0) and keeps q2 both in memory and disk.
    cache_mod.invalidate_cache({"docA::0"}, clear_all=False)
    assert cache.entry_count() == 1
    assert cache.retrieve_cached_response("q1", "g1", query_embedding=[1.0, 0.0, 0.0]) is None
    assert cache.retrieve_cached_response("q2", "g1", query_embedding=[0.0, 1.0, 0.0]) == "r2"

    # A new cache reader sees only q2 on disk.
    reloaded = cache_mod.RAGSemanticCache(embeddings=emb, cache_dir=cache_dir)
    assert reloaded.entry_count() == 1

    # clear_cache removes disk directory and discards in-memory stores.
    cache_mod.clear_cache()
    assert not cache_dir.exists()
    assert cache.entry_count() == 0
    assert reloaded.entry_count() == 0


def test_invalidate_cache_falls_back_to_clear_on_corrupted_disk_cache(cache_env, monkeypatch):
    cache_mod, cache_dir, emb = cache_env
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / "index.faiss").write_bytes(b"corrupt")
    (cache_dir / "index.pkl").write_bytes(b"not-valid-pickle")

    cache_mod.invalidate_cache({"docA::0"}, clear_all=False)
    assert not cache_dir.exists()


def test_apply_pending_processes_and_unlinks_pending_file(cache_env, tmp_path):
    cache_mod, cache_dir, emb = cache_env
    cache = cache_mod.RAGSemanticCache(
        embeddings=emb, cache_dir=cache_dir, flush_batch_size=1
    )
    cache.store_response("q1", "r1", ["src-old"], "g1", query_embedding=[1.0, 0.0, 0.0])
    cache.store_response("q2", "r2", ["src-keep"], "g1", query_embedding=[0.0, 1.0, 0.0])

    gen_dir = tmp_path / "gen-test"
    gen_dir.mkdir()
    pending = gen_dir / "pending_cache.json"
    pending.write_text(
        json.dumps({"source_ids": ["src-old"], "clear_all": False}),
        encoding="utf-8",
    )

    cache_mod.apply_pending(gen_dir)
    assert not pending.exists()
    assert cache.entry_count() == 1
    assert cache.retrieve_cached_response("q2", "g1", query_embedding=[0.0, 1.0, 0.0]) == "r2"

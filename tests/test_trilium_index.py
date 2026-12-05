"""Offline real-FAISS integration; never use the real index or provider credentials."""

import hashlib

from app.trilium_sync import sync_once


class LocalEmbeddings:
    def embed_documents(self, texts):
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text):
        raw = hashlib.sha256(text.encode()).digest()
        return [float(x) / 255 for x in raw[:8]]


class Source:
    url = "http://localhost:1234"
    label = "ragSource"
    notes = {}

    def snapshot(self):
        return self.notes.copy()


def test_real_faiss_create_noop_edit_remove_and_cache_generation(tmp_path, monkeypatch):
    import app.ingest as ingest
    import app.storage as storage
    import app.cache as cache
    import app.metrics as metrics
    from app.retriever import VersionedRetriever

    root = tmp_path / "docs"
    index = tmp_path / "index"
    runtime = tmp_path / "runtime"
    emb = LocalEmbeddings()
    monkeypatch.setattr(metrics, "METRICS_ENABLED", False)
    for module in (ingest,):
        monkeypatch.setattr(module, "DOCS_FOLDER", root)
        monkeypatch.setattr(module, "CURRENT", index / "CURRENT")
        monkeypatch.setattr(module, "GENERATIONS", index / "generations")
        monkeypatch.setattr(module, "get_embeddings", lambda: emb)
    for module in (storage,):
        monkeypatch.setattr(module, "CURRENT", index / "CURRENT")
        monkeypatch.setattr(module, "PREVIOUS", index / "PREVIOUS")
        monkeypatch.setattr(module, "GENERATIONS", index / "generations")
    monkeypatch.setattr(cache, "CACHE_PATH", runtime / "cache")
    monkeypatch.setattr(cache, "CACHE_LOCK_PATH", runtime / "cache.lock")
    monkeypatch.setattr(cache, "get_embeddings", lambda: emb)
    source = Source()
    def cycle():
        return sync_once(source, docs=root, state=runtime / "state.json",
                         sync_lock=runtime / "sync.lock", ingest_lock=runtime / "ingest.lock",
                         ingest_fn=ingest._run)
    source.notes = {"note1234": "# Primeira\nConteúdo inaugural\n"}
    assert cycle()["ingested"]
    first = (index / "CURRENT").read_text()
    retriever = VersionedRetriever(directory=index, embeddings=emb)
    version, store = retriever.snapshot()
    assert store.index.ntotal > 0
    assert all("Primeira" in store.docstore.search(i).page_content or "inaugural" in store.docstore.search(i).page_content for i in store.index_to_docstore_id.values())
    assert cycle()["ingested"] is False
    assert (index / "CURRENT").read_text() == first
    semantic = cache.RAGSemanticCache(emb, cache_dir=runtime / "cache", flush_batch_size=1)
    semantic.store_response("pergunta", "antiga", [], version, query_embedding=emb.embed_query("pergunta"))
    assert semantic.retrieve_cached_response("pergunta", version, query_embedding=emb.embed_query("pergunta")) == "antiga"
    source.notes = {"note1234": "# Segunda\nConteúdo revisado\n"}
    assert cycle()["ingested"]
    newer, store = retriever.snapshot()
    assert newer != version
    assert all("inaugural" not in store.docstore.search(i).page_content for i in store.index_to_docstore_id.values())
    assert semantic.retrieve_cached_response("pergunta", newer, query_embedding=emb.embed_query("pergunta")) is None
    source.notes = {}
    assert cycle()["removed"] == 1
    latest, store = retriever.snapshot()
    assert latest != newer and store is None
    assert (root / "trilium/note1234.md").exists() is False

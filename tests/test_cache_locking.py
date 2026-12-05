"""Offline concurrency and reentrancy tests for app/cache.py FileLock handling."""

from __future__ import annotations

from dataclasses import dataclass
import importlib
import json
from pathlib import Path
import subprocess
import sys
import threading
import time
import types

import pytest


def _load_cache_module(monkeypatch):
    """Import app.cache even when optional LangChain packages are not installed."""
    optional_stubs = {
        "langchain_community": {},
        "langchain_community.vectorstores": {"FAISS": type("FAISS", (), {})},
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

    monkeypatch.setattr(metrics_mod, "METRICS_ENABLED", False)
    return cache_mod


@dataclass
class _FakeDoc:
    page_content: str
    metadata: dict


class _FakeDocstore:
    def __init__(self, docs: dict[str, _FakeDoc]):
        self._dict = dict(docs)

    def search(self, doc_id: str) -> _FakeDoc:
        return self._dict[doc_id]


class _FakeIndex:
    def __init__(self, docstore: _FakeDocstore):
        self._docstore = docstore

    @property
    def ntotal(self) -> int:
        return len(self._docstore._dict)


class _FakeFAISS:
    def __init__(self, docs: dict[str, _FakeDoc] | None = None):
        self.docstore = _FakeDocstore(docs or {})
        self.index_to_docstore_id = {
            i: doc_id for i, doc_id in enumerate(self.docstore._dict)
        }
        self.index = _FakeIndex(self.docstore)

    def delete(self, ids: list[str]) -> None:
        for doc_id in ids:
            self.docstore._dict.pop(doc_id, None)
        self.index_to_docstore_id = {
            i: doc_id for i, doc_id in enumerate(self.docstore._dict)
        }


def _spawn_lock_holder(lock_path: Path):
    """Hold FileLock(lock_path) in a separate OS process until stdin closes."""
    code = (
        "import sys; from filelock import FileLock; "
        "lock = FileLock(sys.argv[1]); "
        "lock.acquire(); "
        "print('LOCKED', flush=True); "
        "sys.stdin.read(); "
        "lock.release()"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", code, str(lock_path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    line = proc.stdout.readline().strip()
    assert line == "LOCKED", f"lock holder failed: {proc.stderr.read()}"
    return proc


def _release_lock_holder(proc: subprocess.Popen) -> None:
    if proc.stdin and not proc.stdin.closed:
        proc.stdin.close()
    proc.wait(timeout=10)


def _create_dummy_cache_files(cache_dir: Path) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / "index.faiss").write_bytes(b"faiss")
    (cache_dir / "index.pkl").write_bytes(b"pkl")


def test_clear_cache_waits_for_cross_process_file_lock(tmp_path, monkeypatch):
    cache_mod = _load_cache_module(monkeypatch)
    cache_dir = tmp_path / "faiss_cache"
    lock_path = tmp_path / "cache.lock"
    _create_dummy_cache_files(cache_dir)
    monkeypatch.setattr(cache_mod, "CACHE_PATH", cache_dir)
    monkeypatch.setattr(cache_mod, "CACHE_LOCK_PATH", lock_path)

    holder = _spawn_lock_holder(lock_path)
    done = threading.Event()
    errors: list[BaseException] = []

    def run_clear():
        try:
            cache_mod.clear_cache()
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)
        finally:
            done.set()

    try:
        t = threading.Thread(target=run_clear)
        t.start()
        assert not done.wait(0.25), "clear_cache() did not wait for CACHE_LOCK_PATH"
        assert cache_dir.exists(), "clear_cache() modified CACHE_PATH while lock was held"
    finally:
        _release_lock_holder(holder)

    assert done.wait(5), "clear_cache() did not complete after lock release"
    t.join(timeout=5)
    assert not errors
    assert not cache_dir.exists()


def test_invalidate_cache_waits_for_cross_process_file_lock(tmp_path, monkeypatch):
    cache_mod = _load_cache_module(monkeypatch)
    cache_dir = tmp_path / "faiss_cache"
    lock_path = tmp_path / "cache.lock"
    _create_dummy_cache_files(cache_dir)
    monkeypatch.setattr(cache_mod, "CACHE_PATH", cache_dir)
    monkeypatch.setattr(cache_mod, "CACHE_LOCK_PATH", lock_path)

    fake_store = _FakeFAISS(
        {
            "c1": _FakeDoc("q1", {"sources_ids": ["src-1"]}),
            "c2": _FakeDoc("q2", {"sources_ids": ["src-2"]}),
        }
    )
    saved_calls = []

    monkeypatch.setattr(cache_mod, "get_embeddings", lambda: object())
    monkeypatch.setattr(cache_mod, "load_faiss", lambda path, emb: fake_store)
    monkeypatch.setattr(
        cache_mod,
        "save_faiss_atomic",
        lambda store, path, emb: saved_calls.append(set(store.docstore._dict)),
    )

    holder = _spawn_lock_holder(lock_path)
    done = threading.Event()
    errors: list[BaseException] = []

    def run_invalidate():
        try:
            cache_mod.invalidate_cache({"src-1"}, clear_all=False)
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)
        finally:
            done.set()

    try:
        t = threading.Thread(target=run_invalidate)
        t.start()
        assert not done.wait(0.25), "invalidate_cache() did not wait for CACHE_LOCK_PATH"
        assert saved_calls == []
    finally:
        _release_lock_holder(holder)

    assert done.wait(5), "invalidate_cache() did not complete after lock release"
    t.join(timeout=5)
    assert not errors
    assert saved_calls == [{"c2"}]


def test_apply_pending_reenters_cache_lock_with_active_cache_without_deadlock(
    tmp_path, monkeypatch
):
    cache_mod = _load_cache_module(monkeypatch)
    cache_dir = tmp_path / "faiss_cache"
    lock_path = tmp_path / "cache.lock"
    generation = tmp_path / "gen1"
    generation.mkdir()
    _create_dummy_cache_files(cache_dir)
    monkeypatch.setattr(cache_mod, "CACHE_PATH", cache_dir)
    monkeypatch.setattr(cache_mod, "CACHE_LOCK_PATH", lock_path)

    disk_store = _FakeFAISS({"c1": _FakeDoc("q1", {"sources_ids": ["src-1"]})})
    mem_store = _FakeFAISS({"c1": _FakeDoc("q1", {"sources_ids": ["src-1"]})})

    monkeypatch.setattr(cache_mod, "get_embeddings", lambda: object())
    monkeypatch.setattr(cache_mod, "load_faiss", lambda path, emb: disk_store)
    monkeypatch.setattr(
        cache_mod,
        "save_faiss_atomic",
        lambda store, path, emb: _create_dummy_cache_files(path),
    )

    active = cache_mod.RAGSemanticCache(embeddings=object(), cache_dir=cache_dir)
    # Leave active._loaded = False so invalidate_sources() triggers _ensure_synced()
    # which acquires active.file_lock while apply_pending() already holds _cache_lock().
    monkeypatch.setattr(active, "_load", lambda: mem_store)

    pending_file = generation / "pending_cache.json"
    pending_file.write_text(
        json.dumps({"source_ids": ["src-1"], "clear_all": False}),
        encoding="utf-8",
    )

    cache_mod.apply_pending(generation)
    assert not pending_file.exists()
    assert mem_store.index.ntotal == 0
    assert disk_store.index.ntotal == 0

    # Also exercise nested apply_pending -> invalidate_cache -> clear_cache (clear_all=True).
    pending_file.write_text(
        json.dumps({"source_ids": [], "clear_all": True}),
        encoding="utf-8",
    )
    cache_mod.apply_pending(generation)
    assert not pending_file.exists()
    assert not cache_dir.exists()
    assert active._store is None


def test_concurrent_flush_and_clear_cache_have_no_abba_deadlock_or_race(
    tmp_path, monkeypatch
):
    cache_mod = _load_cache_module(monkeypatch)
    cache_dir = tmp_path / "faiss_cache"
    lock_path = tmp_path / "cache.lock"
    monkeypatch.setattr(cache_mod, "CACHE_PATH", cache_dir)
    monkeypatch.setattr(cache_mod, "CACHE_LOCK_PATH", lock_path)

    def fake_save(store, path, emb):
        path.mkdir(parents=True, exist_ok=True)
        (path / "index.faiss").write_bytes(b"faiss")
        (path / "index.pkl").write_bytes(b"pkl")

    monkeypatch.setattr(cache_mod, "save_faiss_atomic", fake_save)
    monkeypatch.setattr(cache_mod, "load_faiss", lambda path, emb: _FakeFAISS())

    active = cache_mod.RAGSemanticCache(embeddings=object(), cache_dir=cache_dir)
    errors: list[BaseException] = []
    barrier = threading.Barrier(2)

    def flusher():
        try:
            barrier.wait(timeout=5)
            for _ in range(40):
                with active.lock:
                    active._store = _FakeFAISS({"c1": _FakeDoc("q", {})})
                    active._dirty_count = 1
                active.flush()
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    def clearer():
        try:
            barrier.wait(timeout=5)
            for _ in range(40):
                cache_mod.clear_cache()
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    t1 = threading.Thread(target=flusher)
    t2 = threading.Thread(target=clearer)
    t1.start()
    t2.start()
    t1.join(timeout=15)
    t2.join(timeout=15)

    assert not t1.is_alive(), "flusher deadlocked"
    assert not t2.is_alive(), "clearer deadlocked"
    assert not errors


def test_ensure_synced_recovers_from_transient_fast_path_stat_race(
    tmp_path, monkeypatch
):
    cache_mod = _load_cache_module(monkeypatch)
    cache_dir = tmp_path / "faiss_cache"
    lock_path = tmp_path / "cache.lock"
    monkeypatch.setattr(cache_mod, "CACHE_PATH", cache_dir)
    monkeypatch.setattr(cache_mod, "CACHE_LOCK_PATH", lock_path)

    active = cache_mod.RAGSemanticCache(embeddings=object(), cache_dir=cache_dir)
    active._loaded = True
    active._disk_signature = (1, 2, 3, 4, 5, 6)
    active._store = _FakeFAISS({"c1": _FakeDoc("q", {})})

    calls = {"n": 0}

    def flaky_sig():
        calls["n"] += 1
        if calls["n"] == 1:
            raise FileNotFoundError("simulated concurrent rename")
        return None

    monkeypatch.setattr(active, "_get_disk_signature", flaky_sig)
    with active.lock:
        result = active._ensure_synced()

    assert result is None
    assert calls["n"] == 2
    assert active._disk_signature is None

import atexit
from contextlib import ExitStack, contextmanager
import json
import logging
import shutil
import threading
import time
import uuid
from pathlib import Path
from weakref import WeakSet

from filelock import FileLock
from langchain_community.vectorstores import FAISS

from app.config import (
    CACHE_CLEANUP_INTERVAL,
    CACHE_DISTANCE_THRESHOLD,
    CACHE_FLUSH_BATCH_SIZE,
    CACHE_FLUSH_INTERVAL,
    CACHE_LOCK_PATH,
    CACHE_PATH,
    CACHE_TTL_SECONDS,
    get_embeddings,
)
from app.metrics import record, timed
from app.storage import has_index_files, load_faiss, save_faiss_atomic

log = logging.getLogger(__name__)

_ACTIVE_CACHES: WeakSet["RAGSemanticCache"] = WeakSet()
_FILE_LOCKS_GUARD = threading.Lock()
_FILE_LOCKS: dict[Path, FileLock] = {}
_CACHE_LOCK_STATE = threading.local()


def _get_cache_file_lock(lock_path: Path | str | None = None) -> FileLock:
    """Return the canonical in-process FileLock for a lock file path.

    Reusing one FileLock per resolved path preserves thread-local reentrancy across
    RAGSemanticCache, clear_cache(), invalidate_cache(), and apply_pending() without
    self-deadlocking on Linux flock().
    """
    resolved = Path(CACHE_LOCK_PATH if lock_path is None else lock_path).resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    with _FILE_LOCKS_GUARD:
        lock = _FILE_LOCKS.get(resolved)
        if lock is None:
            lock = FileLock(str(resolved), timeout=30)
            _FILE_LOCKS[resolved] = lock
        return lock


def _matching_active_caches(cache_path: Path) -> list["RAGSemanticCache"]:
    target = cache_path.resolve()
    matched = [
        cache
        for cache in list(_ACTIVE_CACHES)
        if cache.cache_dir.resolve() == target
    ]
    matched.sort(key=id)
    return matched


@contextmanager
def _cache_lock(timeout: float = 60.0):
    """Acquire matching in-memory cache locks and CACHE_LOCK_PATH reentrantly.

    Acquires active RAGSemanticCache.lock instances before FileLock(CACHE_LOCK_PATH),
    matching RAGSemanticCache.flush()/_ensure_synced() to prevent AB-BA deadlocks,
    and tracks per-thread depth so nested calls (apply_pending -> invalidate_cache
    -> clear_cache) reenter cleanly.
    """
    lock_path = Path(CACHE_LOCK_PATH).resolve()
    held: dict[Path, tuple[int, list[RAGSemanticCache]]] | None = getattr(
        _CACHE_LOCK_STATE, "held", None
    )
    if held is None:
        held = {}
        _CACHE_LOCK_STATE.held = held

    existing = held.get(lock_path)
    if existing is not None:
        depth, locked_caches = existing
        held[lock_path] = (depth + 1, locked_caches)
        try:
            yield locked_caches
        finally:
            held[lock_path] = (depth, locked_caches)
        return

    file_lock = _get_cache_file_lock(lock_path)
    locked_caches = _matching_active_caches(CACHE_PATH)
    with ExitStack() as stack:
        for cache in locked_caches:
            stack.enter_context(cache.lock)
        stack.enter_context(file_lock.acquire(timeout=timeout))
        held[lock_path] = (1, locked_caches)
        try:
            yield locked_caches
        finally:
            held.pop(lock_path, None)


def _flush_all_caches() -> None:
    for cache in list(_ACTIVE_CACHES):
        try:
            cache.flush()
        except Exception:
            log.exception("Falha ao persistir cache pendente no encerramento")


atexit.register(_flush_all_caches)


def _entry_matches_sources(doc, ids: set[str]) -> bool:
    sources = doc.metadata.get("sources_ids", [])
    if isinstance(sources, str):
        sources = [sources]
    return isinstance(sources, (list, tuple, set)) and bool(ids.intersection(sources))


def clear_cache() -> None:
    with timed("cache.clear", entries=0):
        with _cache_lock() as active_caches:
            _clear_cache(active_caches)


def _clear_cache(active_caches: list["RAGSemanticCache"] | None = None) -> None:
    caches = (
        _matching_active_caches(CACHE_PATH)
        if active_caches is None
        else active_caches
    )
    for cache in caches:
        cache.discard_memory()
    if CACHE_PATH.exists():
        quarantine = CACHE_PATH.with_name(
            f"{CACHE_PATH.name}.invalid-{uuid.uuid4().hex}"
        )
        CACHE_PATH.rename(quarantine)
        shutil.rmtree(quarantine)
        log.warning("Cache semântico descartado por reconstrução do índice")


def invalidate_cache(ids: set[str], clear_all: bool) -> None:
    with timed("cache.invalidate", sources=len(ids), clear_all=clear_all):
        if not clear_all and not ids:
            return
        with _cache_lock() as active_caches:
            _invalidate_cache(ids, clear_all, active_caches)


def _invalidate_cache(
    ids: set[str],
    clear_all: bool,
    active_caches: list["RAGSemanticCache"] | None = None,
) -> None:
    if clear_all:
        clear_cache()
        return
    if not ids:
        return
    caches = (
        _matching_active_caches(CACHE_PATH)
        if active_caches is None
        else active_caches
    )
    for cache in caches:
        cache.invalidate_sources(ids)
    if not CACHE_PATH.exists():
        return
    if not has_index_files(CACHE_PATH):
        if (CACHE_PATH / "index.faiss").exists() or (CACHE_PATH / "index.pkl").exists():
            clear_cache()
        return
    try:
        embeddings = get_embeddings()
        cache = load_faiss(CACHE_PATH, embeddings)
        doomed = [
            cache_id
            for cache_id in cache.index_to_docstore_id.values()
            if _entry_matches_sources(cache.docstore.search(cache_id), ids)
        ]
        if not doomed:
            return
        cache.delete(ids=doomed)
        save_faiss_atomic(cache, CACHE_PATH, embeddings)
        for active in caches:
            active._refresh_disk_signature(doomed)
        log.info("Cache: %s respostas invalidadas", len(doomed))
    except Exception:
        log.exception("Falha na invalidação seletiva; descartando cache completo")
        clear_cache()


def apply_pending(generation: Path) -> None:
    pending = generation / "pending_cache.json"
    if not pending.exists():
        return
    work = json.loads(pending.read_text(encoding="utf-8"))
    # A API usa o mesmo lock para leitura e escrita do cache.
    with _cache_lock(timeout=60):
        invalidate_cache(set(work["source_ids"]), bool(work["clear_all"]))
    pending.unlink()
    log.info("Invalidação de cache da geração %s concluída", generation.name)


class RAGSemanticCache:
    """Mantém o índice FAISS em memória e persiste alterações em lote no disco."""

    def __init__(
        self,
        embeddings,
        cache_dir: Path | str = CACHE_PATH,
        distance_threshold: float = CACHE_DISTANCE_THRESHOLD,
        ttl_seconds: int = CACHE_TTL_SECONDS,
        cleanup_interval: int = CACHE_CLEANUP_INTERVAL,
        flush_batch_size: int = CACHE_FLUSH_BATCH_SIZE,
        flush_interval: float = CACHE_FLUSH_INTERVAL,
    ):
        self.embeddings = embeddings
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.distance_threshold = distance_threshold
        self.ttl_seconds = ttl_seconds
        self.cleanup_interval = cleanup_interval
        self.flush_batch_size = max(1, int(flush_batch_size))
        self.flush_interval = max(0.0, float(flush_interval))
        self.last_cleanup = 0.0
        self.last_flush = time.monotonic()
        self.lock = threading.RLock()
        self.file_lock = _get_cache_file_lock(CACHE_LOCK_PATH)

        self._store: FAISS | None = None
        self._loaded = False
        self._disk_signature: tuple[int, int, int, int, int, int] | None = None
        self._pending_adds: dict[str, tuple[str, list[float], dict]] = {}
        self._pending_deletes: set[str] = set()
        self._dirty_count = 0
        _ACTIVE_CACHES.add(self)

    def _get_disk_signature(self) -> tuple[int, int, int, int, int, int] | None:
        faiss_file = self.cache_dir / "index.faiss"
        pkl_file = self.cache_dir / "index.pkl"
        has_faiss = faiss_file.is_file()
        has_pkl = pkl_file.is_file()
        if has_faiss and has_pkl:
            s1 = faiss_file.stat()
            s2 = pkl_file.stat()
            return (
                s1.st_ino,
                s1.st_mtime_ns,
                s1.st_size,
                s2.st_ino,
                s2.st_mtime_ns,
                s2.st_size,
            )
        if has_faiss or has_pkl:
            raise RuntimeError("Cache FAISS incompleto")
        return None

    def _refresh_disk_signature(
        self, persisted_deletes: list[str] | None = None
    ) -> None:
        with self.lock:
            if persisted_deletes:
                self._pending_deletes.difference_update(persisted_deletes)
                self._dirty_count = len(self._pending_adds) + len(self._pending_deletes)
            self._disk_signature = self._get_disk_signature()

    def _load(self) -> FAISS | None:
        if not has_index_files(self.cache_dir):
            if (self.cache_dir / "index.faiss").exists() or (
                self.cache_dir / "index.pkl"
            ).exists():
                raise RuntimeError("Cache FAISS incompleto")
            return None
        return load_faiss(self.cache_dir, self.embeddings)

    def _save(self, store: FAISS) -> None:
        """A gravação usa staging, com lock para leitores/escritores cooperativos."""
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        save_faiss_atomic(store, self.cache_dir, self.embeddings)

    def _apply_pending_to_store(self, store: FAISS | None) -> FAISS | None:
        if store is not None and self._pending_deletes:
            existing_deletes = [
                doc_id
                for doc_id in self._pending_deletes
                if doc_id in store.docstore._dict
            ]
            if existing_deletes:
                store.delete(ids=existing_deletes)

        if self._pending_adds:
            missing = [
                (doc_id, q, vec, meta)
                for doc_id, (q, vec, meta) in self._pending_adds.items()
                if store is None or doc_id not in store.docstore._dict
            ]
            if missing:
                text_embeddings = [(q, vec) for _, q, vec, _ in missing]
                metadatas = [meta for _, _, _, meta in missing]
                ids = [doc_id for doc_id, _, _, _ in missing]
                if store is None:
                    store = FAISS.from_embeddings(
                        text_embeddings=text_embeddings,
                        embedding=self.embeddings,
                        metadatas=metadatas,
                        ids=ids,
                    )
                else:
                    store.add_embeddings(
                        text_embeddings=text_embeddings,
                        metadatas=metadatas,
                        ids=ids,
                    )
        return store

    def _ensure_synced(self) -> FAISS | None:
        """Sincroniza o estado em memória apenas quando o disco foi alterado externamente."""
        try:
            current_sig = self._get_disk_signature()
        except (FileNotFoundError, RuntimeError):
            fast_path_ok = False
        else:
            fast_path_ok = self._loaded and current_sig == self._disk_signature
        if fast_path_ok:
            return self._store

        with self.file_lock:
            current_sig = self._get_disk_signature()
            if self._loaded and current_sig == self._disk_signature:
                return self._store

            if current_sig is None:
                if self._loaded and self._disk_signature is not None:
                    # Cache em disco foi descartado externamente (ex.: clear_cache).
                    self._store = None
                    self._pending_adds.clear()
                    self._pending_deletes.clear()
                    self._dirty_count = 0
                self._disk_signature = None
                self._loaded = True
                return self._store

            disk_store = self._load()
            self._store = self._apply_pending_to_store(disk_store)
            self._disk_signature = current_sig
            self._loaded = True
            return self._store

    def _should_flush(self) -> bool:
        if self._dirty_count <= 0:
            return False
        if self._dirty_count >= self.flush_batch_size:
            return True
        return (time.monotonic() - self.last_flush) >= self.flush_interval

    def flush(self) -> bool:
        """Persiste imediatamente no disco as alterações acumuladas em memória."""
        with self.lock:
            if self._dirty_count <= 0:
                self.last_flush = time.monotonic()
                return False

            flush_started = time.perf_counter()
            flush_adds = len(self._pending_adds)
            flush_deletes = len(self._pending_deletes)
            with self.file_lock:
                current_sig = self._get_disk_signature()
                if current_sig != self._disk_signature:
                    if current_sig is None and self._disk_signature is not None:
                        self._store = self._apply_pending_to_store(None)
                    elif current_sig is not None:
                        disk_store = self._load()
                        self._store = self._apply_pending_to_store(disk_store)

                if self._store is not None:
                    self._save(self._store)
                    self._disk_signature = self._get_disk_signature()

                self._pending_adds.clear()
                self._pending_deletes.clear()
                self._dirty_count = 0
                self.last_flush = time.monotonic()
                self._loaded = True
                record(
                    "cache.flush",
                    (time.perf_counter() - flush_started) * 1000,
                    adds=flush_adds,
                    deletes=flush_deletes,
                )
                return True

    def maybe_flush(self) -> bool:
        if not self._should_flush():
            return False
        return self.flush()

    def discard_memory(self) -> None:
        with self.lock:
            self._store = None
            self._pending_adds.clear()
            self._pending_deletes.clear()
            self._dirty_count = 0
            self._disk_signature = None
            self._loaded = True
            self.last_flush = time.monotonic()

    def invalidate_sources(self, ids: set[str]) -> int:
        if not ids:
            return 0
        with self.lock:
            store = self._ensure_synced()
            if store is None or store.index.ntotal == 0:
                return 0
            doomed = [
                doc_id
                for doc_id in store.index_to_docstore_id.values()
                if _entry_matches_sources(store.docstore.search(doc_id), ids)
            ]
            if not doomed:
                return 0
            store.delete(ids=doomed)
            for doc_id in doomed:
                if doc_id in self._pending_adds:
                    del self._pending_adds[doc_id]
                else:
                    self._pending_deletes.add(doc_id)
            self._dirty_count = len(self._pending_adds) + len(self._pending_deletes)
            return len(doomed)

    def preload(self) -> int:
        """Pré-carrega o cache do disco em memória e executa limpeza inicial."""
        with self.lock:
            store = self._ensure_synced()
            self.cleanup_expired()
            return 0 if store is None else store.index.ntotal

    def entry_count(self) -> int:
        with self.lock:
            store = self._ensure_synced()
            return 0 if store is None else store.index.ntotal

    def retrieve_cached_entry(
        self,
        question: str,
        generation: str | None,
        debug: bool = False,
        query_embedding: list[float] | None = None,
        distance_threshold: float | None = None,
        diagnostics_out: dict | None = None,
        language: str | None = None,
    ) -> dict | None:
        threshold = (
            self.distance_threshold
            if distance_threshold is None
            else float(distance_threshold)
        )
        self.maybe_cleanup(debug)
        self.maybe_flush()
        with self.lock:
            store = self._ensure_synced()
            if store is None or store.index.ntotal == 0:
                if diagnostics_out is not None:
                    diagnostics_out.update(
                        {
                            "entries": 0,
                            "threshold": threshold,
                            "nearest_distance": None,
                            "nearest_question": None,
                        }
                    )
                return None
        vector = (
            query_embedding
            if query_embedding is not None
            else self.embeddings.embed_query(question)
        )
        with self.lock:
            store = self._ensure_synced()
            if store is None or store.index.ntotal == 0:
                if diagnostics_out is not None:
                    diagnostics_out.update(
                        {
                            "entries": 0,
                            "threshold": threshold,
                            "nearest_distance": None,
                            "nearest_question": None,
                        }
                    )
                return None
            results = store.similarity_search_with_score_by_vector(vector, k=5)
            now = time.time()
            if debug:
                print(f"[CACHE] Vetores: {store.index.ntotal}; geração: {generation}")
            nearest_valid_distance: float | None = None
            nearest_valid_question: str | None = None
            for doc, distance in results:
                metadata = doc.metadata
                dist_val = float(distance)
                stored_lang = metadata.get("language")
                lang_ok = (
                    language is None
                    or stored_lang is None
                    or stored_lang == language
                )
                valid = (
                    metadata.get("expires_at", 0) > now
                    and metadata.get("generation") == generation
                    and lang_ok
                )
                if valid and (
                    nearest_valid_distance is None or dist_val < nearest_valid_distance
                ):
                    nearest_valid_distance = round(dist_val, 4)
                    nearest_valid_question = doc.page_content
                if debug:
                    print(
                        {
                            "stored_question": doc.page_content,
                            "distance": dist_val,
                            "threshold": threshold,
                            "valid_generation_and_ttl": valid,
                        }
                    )
                if valid and dist_val <= threshold:
                    raw_sources = metadata.get("source_files", [])
                    sources = (
                        [raw_sources]
                        if isinstance(raw_sources, str)
                        else list(raw_sources or [])
                    )
                    if diagnostics_out is not None:
                        diagnostics_out.update(
                            {
                                "entries": store.index.ntotal,
                                "threshold": threshold,
                                "nearest_distance": round(dist_val, 4),
                                "nearest_question": doc.page_content,
                            }
                        )
                    return {
                        "response": metadata.get("response"),
                        "sources": sources,
                        "sources_ids": list(metadata.get("sources_ids", [])),
                        "distance": round(dist_val, 4),
                        "matched_question": doc.page_content,
                    }
            if diagnostics_out is not None:
                diagnostics_out.update(
                    {
                        "entries": store.index.ntotal,
                        "threshold": threshold,
                        "nearest_distance": nearest_valid_distance,
                        "nearest_question": nearest_valid_question,
                    }
                )
            return None

    def retrieve_cached_response(
        self,
        question: str,
        generation: str | None,
        debug: bool = False,
        query_embedding: list[float] | None = None,
    ) -> str | None:
        entry = self.retrieve_cached_entry(
            question,
            generation=generation,
            debug=debug,
            query_embedding=query_embedding,
        )
        return entry["response"] if entry is not None else None

    def store_response(
        self,
        question: str,
        response: str,
        sources_ids: list[str],
        generation: str,
        source_files: list[str] | None = None,
        query_embedding: list[float] | None = None,
        ttl_seconds: int | None = None,
        language: str | None = None,
    ) -> None:
        effective_ttl = self.ttl_seconds if ttl_seconds is None else int(ttl_seconds)
        metadata = {
            "response": response,
            "expires_at": time.time() + effective_ttl,
            "sources_ids": sources_ids,
            "source_files": source_files or [],
            "generation": generation,
        }
        if language is not None:
            metadata["language"] = language
        # Embedding fora do bloqueio para reduzir contenção.
        vector = (
            query_embedding
            if query_embedding is not None
            else self.embeddings.embed_query(question)
        )
        doc_id = uuid.uuid4().hex
        with self.lock:
            store = self._ensure_synced()
            if store is None:
                store = FAISS.from_embeddings(
                    text_embeddings=[(question, vector)],
                    embedding=self.embeddings,
                    metadatas=[metadata],
                    ids=[doc_id],
                )
                self._store = store
            else:
                store.add_embeddings(
                    text_embeddings=[(question, vector)],
                    metadatas=[metadata],
                    ids=[doc_id],
                )
            self._pending_adds[doc_id] = (question, vector, metadata)
            self._dirty_count = len(self._pending_adds) + len(self._pending_deletes)
            if self._should_flush():
                self.flush()

    def cleanup_expired(self, debug: bool = False) -> int:
        with self.lock:
            store = self._ensure_synced()
            if store is None or store.index.ntotal == 0:
                return 0
            now = time.time()
            cleanup_started = time.perf_counter()
            scanned = store.index.ntotal
            expired = []
            for doc_id in store.index_to_docstore_id.values():
                doc = store.docstore.search(doc_id)
                if doc.metadata.get("expires_at", 0) <= now:
                    expired.append(doc_id)
            if expired:
                store.delete(ids=expired)
                for doc_id in expired:
                    if doc_id in self._pending_adds:
                        del self._pending_adds[doc_id]
                    else:
                        self._pending_deletes.add(doc_id)
                self._dirty_count = len(self._pending_adds) + len(self._pending_deletes)
                if self._should_flush():
                    self.flush()
                if debug:
                    print(f"[CACHE] Cleanup: {len(expired)} entradas removidas")
            elif self._should_flush():
                self.flush()
            record(
                "cache.cleanup",
                (time.perf_counter() - cleanup_started) * 1000,
                scanned=scanned,
                removed=len(expired),
                entries=scanned - len(expired),
            )
            return len(expired)

    def maybe_cleanup(self, debug: bool = False) -> None:
        now = time.monotonic()
        if now - self.last_cleanup < self.cleanup_interval:
            return
        with self.lock:
            now = time.monotonic()
            if now - self.last_cleanup >= self.cleanup_interval:
                self.cleanup_expired(debug)
                self.last_cleanup = now

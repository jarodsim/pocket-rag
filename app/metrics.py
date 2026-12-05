"""Registro persistente de métricas de performance (SQLite).

- Os eventos ficam em ``METRICS_PATH/metrics.db``, fora de ``faiss_index/`` e
  ``faiss_cache/``; reconstruir o índice ou limpar o cache não apaga o histórico.
- A gravação é assíncrona (fila + thread em segundo plano, em lote) e nunca
  levanta exceção para quem chama: falha de métrica não pode quebrar uma consulta.
- Nunca se grava o texto da pergunta, apenas um hash curto (``hash_text``).
"""

from __future__ import annotations

import atexit
import hashlib
import json
import logging
import os
import queue
import sqlite3
import threading
import time
from contextlib import contextmanager
from typing import Any, Iterator

from app.config import METRICS_ENABLED, METRICS_PATH, METRICS_RETENTION_DAYS

log = logging.getLogger(__name__)

DB_FILE = "metrics.db"
_BATCH_MAX = 200
_PRUNE_INTERVAL = 24 * 3600

_SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    ts          REAL    NOT NULL,
    kind        TEXT    NOT NULL,
    duration_ms REAL,
    ok          INTEGER NOT NULL DEFAULT 1,
    meta        TEXT
);
CREATE INDEX IF NOT EXISTS idx_events_kind_ts ON events (kind, ts);
CREATE INDEX IF NOT EXISTS idx_events_ts ON events (ts);
"""


def hash_text(text: str) -> str:
    """Hash curto e estável da pergunta (normalizada); o texto nunca é gravado."""
    normalized = " ".join(text.lower().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]


def _db_path():
    return METRICS_PATH / DB_FILE


def _connect() -> sqlite3.Connection:
    METRICS_PATH.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(_db_path(), timeout=10)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA busy_timeout=10000")
    return conn


_schema_ready = False
_schema_lock = threading.Lock()


def _open() -> sqlite3.Connection:
    global _schema_ready
    conn = _connect()
    if not _schema_ready:
        with _schema_lock:
            if not _schema_ready:
                conn.executescript(_SCHEMA)
                conn.commit()
                _schema_ready = True
    return conn


class _Writer:
    def __init__(self) -> None:
        self._queue: queue.SimpleQueue = queue.SimpleQueue()
        self._thread: threading.Thread | None = None
        self._pid = os.getpid()
        self._start_lock = threading.Lock()
        self._drain_lock = threading.Lock()
        self._last_prune = 0.0

    def put(self, row: tuple) -> None:
        self._queue.put(row)
        self._ensure_thread()

    def _ensure_thread(self) -> None:
        pid = os.getpid()
        if self._thread is not None and self._thread.is_alive() and pid == self._pid:
            return
        with self._start_lock:
            if (
                self._thread is not None
                and self._thread.is_alive()
                and pid == self._pid
            ):
                return
            self._pid = pid
            self._thread = threading.Thread(
                target=self._loop, name="metrics-writer", daemon=True
            )
            self._thread.start()

    def _loop(self) -> None:
        while True:
            try:
                self._drain(block=True)
            except Exception:
                log.warning("Falha ao gravar métricas", exc_info=True)
                time.sleep(5)

    def _drain(self, block: bool) -> None:
        rows: list[tuple] = []
        try:
            rows.append(
                self._queue.get(timeout=1.0) if block else self._queue.get_nowait()
            )
        except queue.Empty:
            return
        while len(rows) < _BATCH_MAX:
            try:
                rows.append(self._queue.get_nowait())
            except queue.Empty:
                break
        with self._drain_lock:
            conn = _open()
            try:
                conn.executemany(
                    "INSERT INTO events (ts, kind, duration_ms, ok, meta) "
                    "VALUES (?, ?, ?, ?, ?)",
                    rows,
                )
                conn.commit()
                self._maybe_prune(conn)
            finally:
                conn.close()

    def _maybe_prune(self, conn: sqlite3.Connection) -> None:
        now = time.time()
        if now - self._last_prune < _PRUNE_INTERVAL or METRICS_RETENTION_DAYS <= 0:
            return
        self._last_prune = now
        cutoff = now - METRICS_RETENTION_DAYS * 86400
        conn.execute("DELETE FROM events WHERE ts < ?", (cutoff,))
        conn.commit()

    def flush(self) -> None:
        try:
            while not self._queue.empty():
                self._drain(block=False)
            with self._drain_lock:  # espera uma gravação em andamento terminar
                pass
        except Exception:
            log.warning("Falha ao persistir métricas pendentes", exc_info=True)


_writer = _Writer()
atexit.register(_writer.flush)


def flush() -> None:
    """Grava imediatamente os eventos pendentes (útil em testes/encerramento)."""
    _writer.flush()


def record(
    kind: str,
    duration_ms: float | None = None,
    *,
    ok: bool = True,
    **meta: Any,
) -> None:
    """Registra um evento. Nunca levanta exceção."""
    if not METRICS_ENABLED:
        return
    try:
        _writer.put(
            (
                time.time(),
                kind,
                None if duration_ms is None else round(float(duration_ms), 3),
                1 if ok else 0,
                json.dumps(meta, ensure_ascii=False, default=str) if meta else None,
            )
        )
    except Exception:
        log.debug("Falha ao enfileirar métrica", exc_info=True)


@contextmanager
def timed(kind: str, **meta: Any) -> Iterator[dict[str, Any]]:
    """Mede o bloco e registra o evento. O dict retornado aceita metadados extras."""
    extra: dict[str, Any] = dict(meta)
    start = time.perf_counter()
    ok = True
    try:
        yield extra
    except BaseException as exc:
        ok = False
        extra["error"] = type(exc).__name__  # só o tipo; mensagens podem ter conteúdo
        raise
    finally:
        record(kind, (time.perf_counter() - start) * 1000, ok=ok, **extra)


# ---------------------------------------------------------------------------
# Consulta (dashboard)
# ---------------------------------------------------------------------------

_RANGES = {
    "1h": 3600,
    "6h": 6 * 3600,
    "24h": 24 * 3600,
    "7d": 7 * 86400,
    "30d": 30 * 86400,
    "90d": 90 * 86400,
    "all": 0,
}
_BUCKETS = (60, 300, 900, 3600, 3 * 3600, 6 * 3600, 86400)


def parse_range(value: str) -> int:
    if value not in _RANGES:
        raise ValueError(f"range inválido; use um de: {', '.join(_RANGES)}")
    return _RANGES[value]


def _pick_bucket(span: float) -> int:
    for bucket in _BUCKETS:
        if span / bucket <= 120:
            return bucket
    return _BUCKETS[-1]


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    idx = min(len(values) - 1, max(0, round(pct / 100 * (len(values) - 1))))
    return round(values[idx], 2)


def _query_conn() -> sqlite3.Connection | None:
    flush()
    if not _db_path().exists():
        return None
    conn = _open()
    conn.row_factory = sqlite3.Row
    return conn


def _since(range_s: int) -> float:
    return 0.0 if range_s <= 0 else time.time() - range_s


def summary(range_name: str = "24h") -> dict[str, Any]:
    range_s = parse_range(range_name)
    since = _since(range_s)
    empty: dict[str, Any] = {
        "range": range_name,
        "queries": {"total": 0, "hits": 0, "misses": 0, "errors": 0, "hit_rate": None},
        "kinds": [],
        "slowest_queries": [],
        "configs": [],
        "enabled": METRICS_ENABLED,
    }
    conn = _query_conn()
    if conn is None:
        return empty
    try:
        kinds = []
        for row in conn.execute(
            "SELECT kind, COUNT(*) n, AVG(duration_ms) avg, MAX(duration_ms) max, "
            "SUM(1 - ok) errors FROM events WHERE ts >= ? AND duration_ms IS NOT NULL "
            "GROUP BY kind ORDER BY kind",
            (since,),
        ):
            durations = [
                r[0]
                for r in conn.execute(
                    "SELECT duration_ms FROM events WHERE ts >= ? AND kind = ? "
                    "AND duration_ms IS NOT NULL",
                    (since, row["kind"]),
                )
            ]
            kinds.append(
                {
                    "kind": row["kind"],
                    "count": row["n"],
                    "avg_ms": round(row["avg"], 2),
                    "p50_ms": _percentile(durations, 50),
                    "p95_ms": _percentile(durations, 95),
                    "max_ms": round(row["max"], 2),
                    "errors": row["errors"] or 0,
                }
            )

        q = conn.execute(
            "SELECT "
            " COUNT(*) total, "
            " SUM(json_extract(meta, '$.outcome') = 'hit') hits, "
            " SUM(json_extract(meta, '$.outcome') = 'miss') misses, "
            " SUM(json_extract(meta, '$.outcome') IN ('bypass', 'empty')) other, "
            " SUM(1 - ok) errors "
            "FROM events WHERE kind = 'query' AND ts >= ?",
            (since,),
        ).fetchone()
        hits, misses = q["hits"] or 0, q["misses"] or 0
        queries = {
            "total": q["total"] or 0,
            "hits": hits,
            "misses": misses,
            "other": q["other"] or 0,
            "errors": q["errors"] or 0,
            "hit_rate": round(hits / (hits + misses), 4) if hits + misses else None,
        }

        slowest = [
            {
                "ts": r["ts"],
                "duration_ms": r["duration_ms"],
                "meta": json.loads(r["meta"]) if r["meta"] else {},
            }
            for r in conn.execute(
                "SELECT ts, duration_ms, meta FROM events WHERE kind = 'query' "
                "AND ts >= ? AND ok = 1 ORDER BY duration_ms DESC LIMIT 10",
                (since,),
            )
        ]
        configs = [
            {"ts": r["ts"], "config": json.loads(r["meta"]) if r["meta"] else {}}
            for r in conn.execute(
                "SELECT ts, meta FROM events WHERE kind = 'config' "
                "ORDER BY ts DESC LIMIT 10"
            )
        ]
        return {
            "range": range_name,
            "queries": queries,
            "kinds": kinds,
            "slowest_queries": slowest,
            "configs": configs,
            "enabled": METRICS_ENABLED,
        }
    finally:
        conn.close()


def timeseries(range_name: str = "24h") -> dict[str, Any]:
    range_s = parse_range(range_name)
    since = _since(range_s)
    conn = _query_conn()
    if conn is None:
        return {"range": range_name, "bucket_seconds": 60, "points": []}
    try:
        now = time.time()
        if range_s <= 0:
            first = conn.execute("SELECT MIN(ts) FROM events").fetchone()[0]
            span = now - first if first else 3600
        else:
            span = range_s
        bucket = _pick_bucket(span)
        buckets: dict[int, dict[str, Any]] = {}

        def slot(ts: float) -> dict[str, Any]:
            key = int(ts // bucket) * bucket
            return buckets.setdefault(
                key,
                {
                    "t": key,
                    "queries": 0,
                    "hits": 0,
                    "misses": 0,
                    "errors": 0,
                    "durations": [],
                    "cache_entries": None,
                },
            )

        for r in conn.execute(
            "SELECT ts, duration_ms, ok, json_extract(meta, '$.outcome') outcome "
            "FROM events WHERE kind = 'query' AND ts >= ? ORDER BY ts",
            (since,),
        ):
            b = slot(r["ts"])
            b["queries"] += 1
            if not r["ok"]:
                b["errors"] += 1
                continue
            if r["outcome"] == "hit":
                b["hits"] += 1
            elif r["outcome"] == "miss":
                b["misses"] += 1
            if r["duration_ms"] is not None:
                b["durations"].append(r["duration_ms"])

        for r in conn.execute(
            "SELECT ts, json_extract(meta, '$.entries') entries FROM events "
            "WHERE kind IN ('cache.store', 'cache.cleanup', 'cache.invalidate', "
            "'cache.clear') AND ts >= ? ORDER BY ts",
            (since,),
        ):
            if r["entries"] is not None:
                slot(r["ts"])["cache_entries"] = r["entries"]

        points = []
        for key in sorted(buckets):
            b = buckets[key]
            durations = b.pop("durations")
            decided = b["hits"] + b["misses"]
            b["hit_rate"] = round(b["hits"] / decided, 4) if decided else None
            b["p50_ms"] = _percentile(durations, 50)
            b["p95_ms"] = _percentile(durations, 95)
            points.append(b)
        return {"range": range_name, "bucket_seconds": bucket, "points": points}
    finally:
        conn.close()

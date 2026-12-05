"""Append-only, hash-chained operations audit log (JSONL).

Design goals:
- Strictly append-only: this module exposes NO delete, update, truncate, clear,
  or retention-pruning operations. Files are always opened with O_APPEND
  (and O_NOFOLLOW on POSIX) so Linux chattr +a can enforce kernel-level
  immutability on operations.jsonl while keeping the companion lock file
  writable.
- Cross-process safe: rag-api, mcp-server, trilium-sync, and CLI
  tools share the same log via a FileLock and fsync every entry.
- Tamper-evident: every line carries a monotonic sequence number (seq),
  the previous entry's hash (prev_hash), and its own SHA-256 digest
  (entry_hash). Any deletion, reorder, truncation, or 1-byte edit breaks
  verify_chain().
- Privacy-preserving: secrets/tokens/base64 payloads are redacted and user
  queries are stored only via normalized short hash + length.
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any

from filelock import FileLock

log = logging.getLogger(__name__)

LOG_FILE = "operations.jsonl"
LOCK_FILE = ".operations.lock"
GENESIS_HASH = "0" * 64
SCHEMA_VERSION = 1

VALID_SOURCES = frozenset({"mcp", "api", "sync", "ingest", "system"})
VALID_STATUSES = frozenset({"ok", "error", "denied"})

_RANGES: dict[str, int] = {
    "1h": 3600,
    "6h": 6 * 3600,
    "24h": 24 * 3600,
    "7d": 7 * 86400,
    "30d": 30 * 86400,
    "90d": 90 * 86400,
    "all": 0,
}

_TRUTHY = frozenset({"1", "true", "yes", "on", "sim"})
_FALSY = frozenset({"0", "false", "no", "off", "nao", "não"})

_SENSITIVE_KEY_MARKERS = (
    "token",
    "secret",
    "password",
    "passwd",
    "authorization",
    "api_key",
    "apikey",
    "cookie",
    "credential",
    "private_key",
    "content_b64",
    "base64",
    "bearer",
)

_MAX_STRING_LEN = 400
_MAX_LIST_ITEMS = 50
_MAX_DICT_KEYS = 40
_MAX_DEPTH = 4
_LOCK_TIMEOUT_SECONDS = 10.0
_MAX_QUERY_LIMIT = 500
_MAX_VERIFY_ERRORS = 100


def _parse_bool_env(raw: str | None, default: bool = True) -> bool:
    if raw is None or not raw.strip():
        return default
    norm = raw.strip().lower()
    if norm in _TRUTHY:
        return True
    if norm in _FALSY:
        return False
    return default


AUDIT_LOG_PATH = Path(os.getenv("AUDIT_LOG_PATH", "audit_logs"))
AUDIT_LOG_ENABLED = _parse_bool_env(os.getenv("AUDIT_LOG_ENABLED"), default=True)

_CACHE_LOCK = threading.Lock()
# Cached tail state: (resolved_log_path, st_ino, st_size, last_seq, last_hash)
_TAIL_CACHE: tuple[str, int, int, int, str] | None = None


def hash_text(text: str) -> str:
    """Short stable SHA-256 hash of normalized text; raw query text is never logged."""
    normalized = " ".join(str(text).lower().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]


def query_fingerprint(text: str) -> dict[str, Any]:
    """Return privacy-safe query fingerprint (hash + length)."""
    raw = str(text)
    return {"q_hash": hash_text(raw), "q_len": len(raw)}


def parse_range(value: str) -> int:
    if value not in _RANGES:
        raise ValueError(f"range inválido; use um de: {', '.join(_RANGES)}")
    return _RANGES[value]


def _resolve_dir(log_dir: Path | None = None) -> Path:
    return AUDIT_LOG_PATH if log_dir is None else Path(log_dir)


def get_log_file(log_dir: Path | None = None) -> Path:
    return _resolve_dir(log_dir) / LOG_FILE


def _get_lock_file(log_dir: Path | None = None) -> Path:
    return _resolve_dir(log_dir) / LOCK_FILE


def _reject_symlink_target(base_dir: Path, target: Path) -> None:
    if base_dir.is_symlink() or target.is_symlink():
        raise ValueError(f"Caminho de auditoria não pode ser symlink: {target}")


def _is_sensitive_key(key: str) -> bool:
    lower = key.lower()
    return any(marker in lower for marker in _SENSITIVE_KEY_MARKERS)


def _clean_string(value: str, max_len: int = _MAX_STRING_LEN) -> str:
    cleaned = value.replace("\x00", "").replace("\r", " ").replace("\n", " ").strip()
    if cleaned.lower().startswith("bearer ") and len(cleaned) > 7:
        return "[REDACTED]"
    if len(cleaned) > max_len:
        return cleaned[: max_len - 3] + "..."
    return cleaned


def _sanitize_value(value: Any, *, depth: int = 0) -> Any:
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return _clean_string(value)
    if isinstance(value, Path):
        return _clean_string(str(value))
    if depth >= _MAX_DEPTH:
        return _clean_string(str(value))
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        items = list(value.items())
        for raw_k, raw_v in items[:_MAX_DICT_KEYS]:
            k = _clean_string(str(raw_k), max_len=120)
            if _is_sensitive_key(k):
                out[k] = "[REDACTED]"
            else:
                out[k] = _sanitize_value(raw_v, depth=depth + 1)
        if len(items) > _MAX_DICT_KEYS:
            out["_truncated_keys"] = len(items) - _MAX_DICT_KEYS
        return out
    if isinstance(value, (list, tuple, set, frozenset)):
        seq = list(value)
        sanitized = [_sanitize_value(v, depth=depth + 1) for v in seq[:_MAX_LIST_ITEMS]]
        if len(seq) > _MAX_LIST_ITEMS:
            sanitized.append(f"... (+{len(seq) - _MAX_LIST_ITEMS} more)")
        return sanitized
    return _clean_string(str(value))


def sanitize_details(details: Mapping[str, Any] | None) -> dict[str, Any]:
    """Return a JSON-safe, bounded, secret-redacted details dictionary."""
    if not details:
        return {}
    result = _sanitize_value(dict(details), depth=0)
    return result if isinstance(result, dict) else {}


def sanitize_actor(actor: Mapping[str, Any] | None) -> dict[str, str]:
    """Return a clean actor dictionary (role, transport, optional client)."""
    if not actor:
        return {"role": "system"}
    out: dict[str, str] = {}
    for key in ("role", "transport", "client", "user_agent"):
        raw = actor.get(key)
        if raw is None:
            continue
        cleaned = _clean_string(str(raw), max_len=160)
        if cleaned:
            out[key] = cleaned
    if "role" not in out:
        out["role"] = "system"
    return out


def compute_entry_hash(entry_without_hash: Mapping[str, Any]) -> str:
    """Compute canonical SHA-256 hex digest of an audit entry (excluding entry_hash)."""
    payload = {k: v for k, v in entry_without_hash.items() if k != "entry_hash"}
    canonical = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _read_last_line_bytes(log_file: Path, file_size: int) -> tuple[bytes, bool]:
    """Read the last non-empty line from ``log_file`` by seeking backwards."""
    if file_size <= 0:
        return b"", False

    chunk_size = min(file_size, 65536)
    with log_file.open("rb") as f:
        f.seek(file_size - 1)
        ends_with_newline = f.read(1) == b"\n"

        offset = file_size
        buf = b""
        while offset > 0:
            read_len = min(chunk_size, offset)
            offset -= read_len
            f.seek(offset)
            buf = f.read(read_len) + buf
            lines = [ln for ln in buf.splitlines() if ln.strip()]
            # If we have at least 2 lines or reached start of file, the last line is complete.
            if len(lines) >= 2 or offset == 0:
                return (lines[-1] if lines else b""), (not ends_with_newline)
            chunk_size = min(chunk_size * 2, 1024 * 1024)
    return b"", (not ends_with_newline)


def _count_nonempty_lines(log_file: Path) -> int:
    count = 0
    with log_file.open("rb") as f:
        for line in f:
            if line.strip():
                count += 1
    return count


def _read_tail_state_locked(log_file: Path) -> tuple[int, str, bool]:
    """Determine (last_seq, last_hash, needs_leading_newline) while holding FileLock."""
    global _TAIL_CACHE

    if not log_file.exists():
        return 0, GENESIS_HASH, False

    st = os.lstat(log_file)
    if st.st_size == 0:
        return 0, GENESIS_HASH, False

    resolved = str(log_file.resolve())
    with _CACHE_LOCK:
        if (
            _TAIL_CACHE is not None
            and _TAIL_CACHE[0] == resolved
            and _TAIL_CACHE[1] == st.st_ino
            and _TAIL_CACHE[2] == st.st_size
        ):
            return _TAIL_CACHE[3], _TAIL_CACHE[4], False

    last_line, needs_nl = _read_last_line_bytes(log_file, st.st_size)
    if not last_line:
        return 0, GENESIS_HASH, needs_nl

    try:
        parsed = json.loads(last_line.decode("utf-8"))
        if (
            isinstance(parsed, dict)
            and isinstance(parsed.get("seq"), int)
            and not isinstance(parsed.get("seq"), bool)
            and parsed["seq"] >= 1
            and isinstance(parsed.get("entry_hash"), str)
            and len(parsed["entry_hash"]) == 64
        ):
            return parsed["seq"], parsed["entry_hash"], needs_nl
    except (UnicodeDecodeError, ValueError):
        pass

    # Tail was corrupted externally (or partial crash); never overwrite existing data.
    # Chain from the hash of the raw corrupted tail so verify_chain() flags the exact break.
    line_count = _count_nonempty_lines(log_file)
    corrupt_ref = "corrupted:" + hashlib.sha256(last_line).hexdigest()[:54]
    return line_count, corrupt_ref, needs_nl


def _append_bytes_only(log_file: Path, data: bytes) -> os.stat_result:
    """Write bytes strictly using O_APPEND (+ O_NOFOLLOW) and fsync."""
    flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    fd = os.open(str(log_file), flags, 0o640)
    try:
        view = memoryview(data)
        while view:
            written = os.write(fd, view)
            if written <= 0:
                raise OSError("os.write returned 0 bytes")
            view = view[written:]
        os.fsync(fd)
        return os.fstat(fd)
    finally:
        os.close(fd)


def record_operation(
    source: str,
    action: str,
    *,
    status: str = "ok",
    actor: Mapping[str, Any] | None = None,
    duration_ms: float | None = None,
    details: Mapping[str, Any] | None = None,
    log_dir: Path | None = None,
    enabled: bool | None = None,
) -> dict[str, Any] | None:
    """Append a single tamper-evident operation entry to operations.jsonl.

    Never raises on I/O failures so operational logging cannot break live calls;
    returns the written entry dict on success or None if disabled/failed.
    """
    global _TAIL_CACHE

    is_enabled = AUDIT_LOG_ENABLED if enabled is None else bool(enabled)
    if not is_enabled:
        return None

    norm_source = str(source or "system").strip().lower()
    if norm_source not in VALID_SOURCES:
        norm_source = "system"

    norm_status = str(status or "ok").strip().lower()
    if norm_status not in VALID_STATUSES:
        norm_status = "error"

    norm_action = _clean_string(str(action or "unknown"), max_len=200) or "unknown"

    try:
        base_dir = _resolve_dir(log_dir)
        log_file = get_log_file(base_dir)
        lock_file = _get_lock_file(base_dir)

        _reject_symlink_target(base_dir, log_file)
        base_dir.mkdir(parents=True, exist_ok=True)
        _reject_symlink_target(base_dir, lock_file)

        with FileLock(str(lock_file), timeout=_LOCK_TIMEOUT_SECONDS):
            _reject_symlink_target(base_dir, log_file)
            last_seq, prev_hash, needs_leading_nl = _read_tail_state_locked(log_file)
            ts = round(time.time(), 6)
            ts_iso = (
                datetime.fromtimestamp(ts, tz=timezone.utc)
                .isoformat()
                .replace("+00:00", "Z")
            )
            entry: dict[str, Any] = {
                "v": SCHEMA_VERSION,
                "seq": last_seq + 1,
                "ts": ts,
                "ts_iso": ts_iso,
                "source": norm_source,
                "action": norm_action,
                "status": norm_status,
                "actor": sanitize_actor(actor),
                "duration_ms": (
                    None if duration_ms is None else round(float(duration_ms), 3)
                ),
                "pid": os.getpid(),
                "details": sanitize_details(details),
                "prev_hash": prev_hash,
            }
            entry["entry_hash"] = compute_entry_hash(entry)
            line = (
                json.dumps(
                    entry,
                    sort_keys=True,
                    separators=(",", ":"),
                    ensure_ascii=False,
                )
                + "\n"
            )
            raw = (("\n" if needs_leading_nl else "") + line).encode("utf-8")
            st = _append_bytes_only(log_file, raw)
            resolved = str(log_file.resolve())
            with _CACHE_LOCK:
                _TAIL_CACHE = (
                    resolved,
                    st.st_ino,
                    st.st_size,
                    entry["seq"],
                    entry["entry_hash"],
                )
            return entry
    except Exception:
        log.error(
            "Falha ao registrar operação no log de auditoria (%s/%s)",
            norm_source,
            norm_action,
            exc_info=True,
        )
        return None


@contextmanager
def audit_operation(
    source: str,
    action: str,
    *,
    actor: Mapping[str, Any] | None = None,
    details: Mapping[str, Any] | None = None,
    log_dir: Path | None = None,
    enabled: bool | None = None,
) -> Iterator[dict[str, Any]]:
    """Measure and record an operation, automatically tagging errors and denials."""
    ctx: dict[str, Any] = {
        "status": "ok",
        "actor": dict(actor) if actor else None,
        "details": dict(details) if details else {},
    }
    started = time.perf_counter()
    try:
        yield ctx
    except PermissionError as exc:
        ctx["status"] = "denied"
        ctx["details"]["error_type"] = type(exc).__name__
        ctx["details"]["reason"] = _clean_string(str(exc), max_len=240)
        raise
    except BaseException as exc:
        http_status = getattr(exc, "status_code", None)
        if isinstance(http_status, int) and http_status in (401, 403):
            ctx["status"] = "denied"
            ctx["details"]["http_status"] = http_status
        else:
            ctx["status"] = "error"
            if isinstance(http_status, int):
                ctx["details"]["http_status"] = http_status
        ctx["details"]["error_type"] = type(exc).__name__
        detail_msg = getattr(exc, "detail", None)
        if detail_msg:
            ctx["details"]["error_detail"] = _clean_string(str(detail_msg), max_len=240)
        raise
    finally:
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        record_operation(
            source,
            action,
            status=str(ctx.get("status") or "ok"),
            actor=ctx.get("actor"),
            duration_ms=elapsed_ms,
            details=ctx.get("details"),
            log_dir=log_dir,
            enabled=enabled,
        )


# ---------------------------------------------------------------------------
# Read-only querying & cryptographic chain verification
# ---------------------------------------------------------------------------


def verify_chain(*, log_dir: Path | None = None) -> dict[str, Any]:
    """Verify the entire operations.jsonl hash chain from line 1 to EOF (read-only)."""
    log_file = get_log_file(log_dir)
    if not log_file.exists():
        return {
            "valid": True,
            "exists": False,
            "path": str(log_file),
            "total_entries": 0,
            "first_seq": None,
            "last_seq": None,
            "first_ts": None,
            "last_ts": None,
            "last_hash": None,
            "error_count": 0,
            "errors": [],
        }

    errors: list[dict[str, Any]] = []
    error_count = 0
    total_entries = 0
    expected_seq = 1
    expected_prev_hash = GENESIS_HASH
    first_seq: int | None = None
    last_seq: int | None = None
    first_ts: float | None = None
    last_ts: float | None = None
    last_hash: str | None = None

    def add_error(line_no: int, seq: Any, reason: str) -> None:
        nonlocal error_count
        error_count += 1
        if len(errors) < _MAX_VERIFY_ERRORS:
            errors.append({"line": line_no, "seq": seq, "reason": reason})

    with log_file.open("rb") as f:
        for line_no, raw_line in enumerate(f, start=1):
            stripped = raw_line.strip()
            if not stripped:
                add_error(line_no, None, "empty line inside append-only log")
                continue

            total_entries += 1
            try:
                entry = json.loads(stripped.decode("utf-8"))
            except (UnicodeDecodeError, ValueError) as exc:
                add_error(line_no, None, f"invalid JSON: {exc}")
                expected_seq += 1
                expected_prev_hash = (
                    "corrupted:" + hashlib.sha256(stripped).hexdigest()[:54]
                )
                continue

            if not isinstance(entry, dict):
                add_error(line_no, None, "entry is not a JSON object")
                expected_seq += 1
                expected_prev_hash = (
                    "corrupted:" + hashlib.sha256(stripped).hexdigest()[:54]
                )
                continue

            seq = entry.get("seq")
            prev_hash = entry.get("prev_hash")
            stored_hash = entry.get("entry_hash")
            ts = entry.get("ts")

            if first_seq is None and isinstance(seq, int):
                first_seq = seq
            if isinstance(seq, int):
                last_seq = seq
            if first_ts is None and isinstance(ts, (int, float)):
                first_ts = float(ts)
            if isinstance(ts, (int, float)):
                last_ts = float(ts)

            if seq != expected_seq:
                add_error(
                    line_no,
                    seq,
                    f"sequence gap or mismatch: expected {expected_seq}, got {seq!r}",
                )
            if prev_hash != expected_prev_hash:
                add_error(
                    line_no,
                    seq,
                    "prev_hash mismatch (possible deletion, reorder, or truncation)",
                )

            computed = compute_entry_hash(entry)
            if not isinstance(stored_hash, str) or stored_hash != computed:
                add_error(
                    line_no,
                    seq,
                    "entry_hash mismatch (possible content tampering)",
                )

            if isinstance(seq, int) and not isinstance(seq, bool):
                expected_seq = seq + 1
            else:
                expected_seq += 1

            if isinstance(stored_hash, str):
                expected_prev_hash = stored_hash
                last_hash = stored_hash
            else:
                expected_prev_hash = computed
                last_hash = computed

    return {
        "valid": error_count == 0,
        "exists": True,
        "path": str(log_file),
        "total_entries": total_entries,
        "first_seq": first_seq,
        "last_seq": last_seq,
        "first_ts": first_ts,
        "last_ts": last_ts,
        "last_hash": last_hash,
        "error_count": error_count,
        "errors": errors,
    }


def query_operations(
    *,
    source: str | None = None,
    action: str | None = None,
    status: str | None = None,
    actor_role: str | None = None,
    range_name: str | None = None,
    since: float | None = None,
    until: float | None = None,
    search: str | None = None,
    limit: int = 100,
    offset: int = 0,
    order: str = "desc",
    log_dir: Path | None = None,
) -> dict[str, Any]:
    """Read and filter entries from operations.jsonl (strictly read-only)."""
    if order not in ("desc", "asc"):
        raise ValueError("order inválido; use 'desc' ou 'asc'")
    try:
        clamped_limit = max(1, min(int(limit), _MAX_QUERY_LIMIT))
        clamped_offset = max(0, int(offset))
    except (TypeError, ValueError) as exc:
        raise ValueError("limit e offset devem ser inteiros") from exc

    effective_since = since
    if range_name is not None:
        span = parse_range(range_name)
        if span > 0:
            range_since = time.time() - span
            effective_since = (
                range_since
                if effective_since is None
                else max(effective_since, range_since)
            )

    sources_filter: set[str] | None = None
    if source:
        sources_filter = {
            part.strip().lower() for part in str(source).split(",") if part.strip()
        }
        invalid_sources = sources_filter - VALID_SOURCES
        if invalid_sources:
            raise ValueError(
                f"source inválido: {', '.join(sorted(invalid_sources))}; "
                f"use: {', '.join(sorted(VALID_SOURCES))}"
            )

    statuses_filter: set[str] | None = None
    if status:
        statuses_filter = {
            part.strip().lower() for part in str(status).split(",") if part.strip()
        }
        invalid_statuses = statuses_filter - VALID_STATUSES
        if invalid_statuses:
            raise ValueError(
                f"status inválido: {', '.join(sorted(invalid_statuses))}; "
                f"use: {', '.join(sorted(VALID_STATUSES))}"
            )

    action_needle = action.strip().lower() if action else None
    role_needle = actor_role.strip().lower() if actor_role else None
    search_needle = search.strip().lower() if search else None

    log_file = get_log_file(log_dir)
    if not log_file.exists():
        return {
            "enabled": AUDIT_LOG_ENABLED,
            "path": str(log_file),
            "total_entries": 0,
            "total_matched": 0,
            "corrupted_lines": 0,
            "limit": clamped_limit,
            "offset": clamped_offset,
            "order": order,
            "summary": {"by_source": {}, "by_status": {}},
            "entries": [],
        }

    total_entries = 0
    corrupted_lines = 0
    matched: list[dict[str, Any]] = []
    by_source: Counter[str] = Counter()
    by_status: Counter[str] = Counter()

    with log_file.open("rb") as f:
        for raw_line in f:
            stripped = raw_line.strip()
            if not stripped:
                continue
            total_entries += 1
            try:
                entry = json.loads(stripped.decode("utf-8"))
                if not isinstance(entry, dict):
                    corrupted_lines += 1
                    continue
            except (UnicodeDecodeError, ValueError):
                corrupted_lines += 1
                continue

            ts = entry.get("ts")
            if effective_since is not None and (
                not isinstance(ts, (int, float)) or float(ts) < effective_since
            ):
                continue
            if until is not None and (
                not isinstance(ts, (int, float)) or float(ts) > until
            ):
                continue

            entry_source = str(entry.get("source") or "").lower()
            entry_status = str(entry.get("status") or "").lower()
            entry_action = str(entry.get("action") or "")
            actor = entry.get("actor") if isinstance(entry.get("actor"), dict) else {}
            entry_role = str(actor.get("role") or "").lower()

            if sources_filter and entry_source not in sources_filter:
                continue
            if statuses_filter and entry_status not in statuses_filter:
                continue
            if action_needle and action_needle not in entry_action.lower():
                continue
            if role_needle and entry_role != role_needle:
                continue
            if search_needle:
                haystack = json.dumps(
                    {
                        "source": entry_source,
                        "action": entry_action,
                        "status": entry_status,
                        "actor": actor,
                        "details": entry.get("details"),
                    },
                    ensure_ascii=False,
                ).lower()
                if search_needle not in haystack:
                    continue

            by_source[entry_source] += 1
            by_status[entry_status] += 1
            matched.append(entry)

    if order == "desc":
        matched.reverse()

    page = matched[clamped_offset : clamped_offset + clamped_limit]
    return {
        "enabled": AUDIT_LOG_ENABLED,
        "path": str(log_file),
        "total_entries": total_entries,
        "total_matched": len(matched),
        "corrupted_lines": corrupted_lines,
        "limit": clamped_limit,
        "offset": clamped_offset,
        "order": order,
        "summary": {
            "by_source": dict(sorted(by_source.items())),
            "by_status": dict(sorted(by_status.items())),
        },
        "entries": page,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Ferramenta somente leitura para inspecionar e verificar o log de operações."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_verify = sub.add_parser(
        "verify", help="Verifica a integridade da cadeia SHA-256 do log"
    )
    p_verify.add_argument("--path", type=Path, default=None, help="Diretório do log")
    p_verify.add_argument("--json", action="store_true", dest="as_json")

    p_list = sub.add_parser("list", help="Lista entradas recentes do log")
    p_list.add_argument("--path", type=Path, default=None, help="Diretório do log")
    p_list.add_argument("--source", default=None)
    p_list.add_argument("--status", default=None)
    p_list.add_argument("--action", default=None)
    p_list.add_argument("--role", default=None)
    p_list.add_argument("--range", dest="range_name", default="24h")
    p_list.add_argument("--search", default=None)
    p_list.add_argument("--limit", type=int, default=50)
    p_list.add_argument("--offset", type=int, default=0)
    p_list.add_argument("--order", choices=("desc", "asc"), default="desc")
    p_list.add_argument("--json", action="store_true", dest="as_json")

    args = parser.parse_args(argv)

    if args.command == "verify":
        report = verify_chain(log_dir=args.path)
        if args.as_json:
            print(json.dumps(report, indent=2, ensure_ascii=False))
        else:
            state = (
                "OK (íntegro)"
                if report["valid"]
                else "FALHA (adulteração/corrupção detectada)"
            )
            print(f"Integridade: {state}")
            print(f"Arquivo:     {report['path']}")
            print(f"Entradas:    {report['total_entries']}")
            if report["last_seq"] is not None:
                print(f"Última seq:  {report['last_seq']} ({report['last_hash']})")
            if report["errors"]:
                print(f"Erros ({report['error_count']}):")
                for err in report["errors"]:
                    print(
                        f"  - linha {err['line']} (seq={err['seq']}): {err['reason']}"
                    )
        return 0 if report["valid"] else 1

    try:
        result = query_operations(
            source=args.source,
            action=args.action,
            status=args.status,
            actor_role=args.role,
            range_name=args.range_name,
            search=args.search,
            limit=args.limit,
            offset=args.offset,
            order=args.order,
            log_dir=args.path,
        )
    except ValueError as exc:
        print(f"Erro: {exc}", file=sys.stderr)
        return 2

    if args.as_json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        for entry in result["entries"]:
            actor = entry.get("actor") or {}
            dur = (
                f"{entry['duration_ms']:.1f}ms"
                if entry.get("duration_ms") is not None
                else "-"
            )
            print(
                f"#{entry.get('seq')} {entry.get('ts_iso')} "
                f"[{entry.get('source')}/{entry.get('status')}] "
                f"{entry.get('action')} "
                f"role={actor.get('role', '-')} dur={dur} "
                f"details={json.dumps(entry.get('details') or {}, ensure_ascii=False)}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

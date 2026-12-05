"""Read-only Trilium mirror into the existing incremental RAG ingestion."""

import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import re
import signal
import threading
from typing import Callable

from filelock import FileLock

from app.audit_log import audit_operation
from app.config import DOCS_FOLDER, LOCK_PATH
from app.storage import write_json_atomic, write_text_atomic

log = logging.getLogger(__name__)
_ID = re.compile(r"[A-Za-z0-9_]{4,32}\Z")
_DEFAULT_STATE = Path("rag_runtime/trilium.json")
_DEFAULT_SYNC_LOCK = Path("rag_runtime/trilium-sync.lock")


def _safe_path(path: Path) -> None:
    """Reject symlinks anywhere below the configured workspace."""
    for part in (path, *path.parents):
        if part.is_symlink():
            raise ValueError("Caminho gerenciado contém symlink")


def _load_manifest(path: Path, url: str, label: str) -> dict:
    _safe_path(path)
    if not path.exists():
        return {"version": 1, "url": url, "label": label, "managed_ids": [],
                "pending": False, "last_success": None}
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError("Manifesto inválido") from exc
    if (not isinstance(obj, dict) or type(obj.get("version")) is not int or obj["version"] != 1
            or type(obj.get("pending")) is not bool
            or not isinstance(obj.get("managed_ids"), list)
            or not isinstance(obj.get("url"), str)
            or not isinstance(obj.get("label"), str)
            or obj.get("last_success") is not None and not isinstance(obj.get("last_success"), str)):
        raise ValueError("Manifesto inválido")
    ids = obj["managed_ids"]
    if any(not isinstance(i, str) or not _ID.fullmatch(i) for i in ids) or len(set(ids)) != len(ids):
        raise ValueError("Manifesto com IDs inválidos")
    if obj["url"] != url or obj["label"] != label:
        raise ValueError("Manifesto pertence a outra origem ou label")
    return obj


def _changes(notes: dict[str, str], docs: Path, owned: set[str]) -> tuple[dict[str, str], set[str], dict]:
    _safe_path(docs)
    root = docs / "trilium"
    _safe_path(root)
    if not isinstance(notes, dict):
        raise ValueError("Fotografia remota inválida")
    if any(not isinstance(i, str) or not _ID.fullmatch(i) or not isinstance(v, str)
           for i, v in notes.items()):
        raise ValueError("ID ou conteúdo remoto inválido")
    for i in owned | notes.keys():
        target = root / f"{i}.md"
        _safe_path(target)
        if target.exists() and not target.is_file():
            raise ValueError("Colisão com caminho não regular")
        if i not in owned and target.exists():
            raise ValueError("colisão com arquivo manual no espelho")
    changed = {}
    added = updated = 0
    for i, content in notes.items():
        target = root / f"{i}.md"
        if not target.exists() or target.read_bytes() != content.encode("utf-8"):
            changed[i] = content
            if i in owned:
                updated += 1
            else:
                added += 1
    removed = owned - notes.keys()
    return changed, removed, {"added": added, "updated": updated, "removed": len(removed)}


def sync_once(source, *, docs: Path = DOCS_FOLDER, state: Path = _DEFAULT_STATE,
              ingest_lock: Path = LOCK_PATH, sync_lock: Path = _DEFAULT_SYNC_LOCK,
              ingest_fn: Callable[[], None] | None = None, dry_run: bool = False) -> dict:
    """Fetch remote state first; hold ingestion lock for the entire local transaction."""
    action = "trilium.sync_dry_run" if dry_run else "trilium.sync"
    init_details = {
        "label": getattr(source, "label", None),
        "dry_run": bool(dry_run),
    }
    with audit_operation(
        "sync",
        action,
        actor={"role": "system", "transport": "worker"},
        details=init_details,
    ) as audit:
        if not dry_run:
            _safe_path(sync_lock)
            sync_lock.parent.mkdir(parents=True, exist_ok=True)
        with (nullcontext() if dry_run else FileLock(str(sync_lock))):
            manifest = _load_manifest(state, source.url, source.label)
            notes = source.snapshot()
            if not isinstance(notes, dict):
                raise ValueError("Fotografia remota inválida")
            # The mirror lock and the ingestion lock have the same order in every cycle.
            if not dry_run:
                _safe_path(ingest_lock)
                ingest_lock.parent.mkdir(parents=True, exist_ok=True)
            with (nullcontext() if dry_run else FileLock(str(ingest_lock))):
                # Re-read under the ingestion lock in case another writer touched state.
                manifest = _load_manifest(state, source.url, source.label)
                owned = set(manifest["managed_ids"])
                changed, removed, counts = _changes(notes, docs, owned)
                pending = manifest["pending"]
                added_ids = sorted(i for i in changed if i not in owned)
                updated_ids = sorted(i for i in changed if i in owned)
                removed_ids = sorted(removed)
                if dry_run:
                    details = {"added": added_ids,
                               "updated": updated_ids,
                               "removed": removed_ids}
                    audit["details"].update(
                        added=counts["added"],
                        updated=counts["updated"],
                        removed=counts["removed"],
                        ingested=False,
                        noop=not (changed or removed),
                        added_ids=added_ids,
                        updated_ids=updated_ids,
                        removed_ids=removed_ids,
                    )
                    return {**counts, "ingested": False, "details": details}
                ingested = bool(changed or removed or pending)
                if ingested:
                    journal = {**manifest, "managed_ids": sorted(owned | notes.keys()), "pending": True}
                    write_json_atomic(state, journal)
                    for i, content in sorted(changed.items()):
                        write_text_atomic(docs / "trilium" / f"{i}.md", content)
                    for i in removed_ids:
                        (docs / "trilium" / f"{i}.md").unlink(missing_ok=True)
                    if ingest_fn is None:
                        from app.ingest import _run
                        ingest_fn = _run
                    ingest_fn()
                write_json_atomic(state, {**manifest, "managed_ids": sorted(notes),
                                          "pending": False,
                                          "last_success": datetime.now(timezone.utc).isoformat()})
                audit["details"].update(
                    added=counts["added"],
                    updated=counts["updated"],
                    removed=counts["removed"],
                    ingested=ingested,
                    noop=not ingested,
                    added_ids=added_ids,
                    updated_ids=updated_ids,
                    removed_ids=removed_ids,
                )
                return {**counts, "ingested": ingested}


def _settings() -> tuple:
    from urllib.parse import urlsplit
    url = os.getenv("TRILIUM_URL", "").rstrip("/")
    token = os.getenv("TRILIUM_TOKEN", "")
    label = os.getenv("TRILIUM_LABEL", "ragSource")
    parsed = urlsplit(url)
    if (parsed.scheme not in ("http", "https") or not parsed.netloc or parsed.username
            or parsed.password or parsed.query or parsed.fragment or parsed.path not in ("", "/")
            or not token or not re.fullmatch(r"[\w-]+", label)):
        raise ValueError("Configuração Trilium inválida (URL, token ou label)")
    try:
        interval = int(os.getenv("TRILIUM_SYNC_INTERVAL_SECONDS", "300"))
        timeout = float(os.getenv("TRILIUM_TIMEOUT_SECONDS", "30"))
        limit = int(os.getenv("TRILIUM_MAX_NOTES", "10000"))
        if interval < 1 or timeout <= 0 or limit < 1:
            raise ValueError
    except ValueError as exc:
        raise ValueError("Configuração Trilium inválida (intervalo, timeout ou limite)") from exc
    return url, token, label, interval, timeout, limit


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sincronização somente leitura Trilium → RAG")
    parser.add_argument("--once", action="store_true", help="executar apenas um ciclo")
    parser.add_argument("--dry-run", action="store_true", help="prever diferenças sem escrever nada")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        from app.trilium_client import TriliumClient
        url, token, label, interval, timeout, limit = _settings()
        source = TriliumClient(url, token, label=label, timeout=timeout, max_notes=limit)
        state = Path(os.getenv("TRILIUM_STATE_PATH", str(_DEFAULT_STATE)))
        stop = threading.Event()
        if not args.once and not args.dry_run:
            signal.signal(signal.SIGTERM, lambda *_: stop.set())
            signal.signal(signal.SIGINT, lambda *_: stop.set())
        while not stop.is_set():
            try:
                result = sync_once(source, state=state, dry_run=args.dry_run)
                log.info("Ciclo: %s adicionadas, %s atualizadas, %s removidas; ingestão=%s",
                         result["added"], result["updated"], result["removed"], result["ingested"])
                if args.dry_run:
                    for operation, ids in result["details"].items():
                        for note_id in ids:
                            log.info("Simulação %s: %s", operation, note_id)
            except Exception as exc:
                if isinstance(exc, ValueError) and str(exc) == "Manifesto pertence a outra origem ou label":
                    log.error("Ciclo interrompido: manifesto pertence a outra origem ou label; verifique o estado antes de migrar")
                else:
                    log.error("Ciclo interrompido (%s)", type(exc).__name__)
                if args.once or args.dry_run:
                    return 1
            if args.once or args.dry_run:
                break
            stop.wait(interval)
        return 0
    except ValueError as exc:
        log.error("Configuração inválida (%s)", type(exc).__name__)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

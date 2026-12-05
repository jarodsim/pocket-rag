import hashlib
import json
import logging
import os
import shutil
import uuid
from pathlib import Path
from typing import Any

from langchain_community.vectorstores import FAISS
from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings

from app.config import CURRENT, GENERATIONS, PREVIOUS, get_embeddings

log = logging.getLogger(__name__)


def write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with tmp.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def write_text_atomic(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with tmp.open("w", encoding="utf-8") as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_pointer(path: Path) -> str | None:
    if not path.is_file():
        return None
    value = path.read_text(encoding="utf-8").strip()
    if not value or value in (".", "..") or Path(value).name != value:
        raise ValueError(f"Ponteiro de geração inválido: {path}")
    return value


def has_index_files(folder: Path) -> bool:
    return (folder / "index.faiss").is_file() and (folder / "index.pkl").is_file()


def load_faiss(folder: Path, embeddings: NVIDIAEmbeddings | None = None) -> FAISS:
    if not has_index_files(folder):
        raise FileNotFoundError(f"Arquivos FAISS ausentes/incompletos em {folder}")
    emb = embeddings or get_embeddings()
    vs = FAISS.load_local(str(folder), emb, allow_dangerous_deserialization=True)
    mapping = vs.index_to_docstore_id
    if len(mapping) != vs.index.ntotal or set(mapping) != set(range(vs.index.ntotal)):
        raise ValueError(f"FAISS: mapeamento de posições inconsistente ({folder})")
    if len(set(mapping.values())) != len(mapping):
        raise ValueError(f"FAISS: IDs duplicados ({folder})")
    for doc_id in mapping.values():
        if not hasattr(vs.docstore.search(doc_id), "metadata"):
            raise ValueError(f"FAISS: docstore não contém {doc_id!r}")
    return vs


def save_faiss_atomic(
    store: FAISS, target_dir: Path, embeddings: NVIDIAEmbeddings | None = None
) -> None:
    """Grava um índice FAISS usando diretório de staging e troca atômica com rollback."""
    staging = target_dir.with_name(f"{target_dir.name}.tmp-{uuid.uuid4().hex}")
    backup = target_dir.with_name(f"{target_dir.name}.bak-{uuid.uuid4().hex}")
    try:
        store.save_local(str(staging))
        load_faiss(staging, embeddings)
        target_dir.rename(backup)
        try:
            staging.rename(target_dir)
        except BaseException:
            backup.rename(target_dir)
            raise
        shutil.rmtree(backup)
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def read_registry(path: Path) -> dict[str, dict]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Registro inválido: {path}")
    result = {}
    for name, value in raw.items():
        if not (
            isinstance(name, str)
            and isinstance(value, dict)
            and isinstance(value.get("hash"), str)
            and isinstance(value.get("num_chunks"), int)
            and value["num_chunks"] >= 0
        ):
            raise ValueError(f"Registro inválido para {name!r}")
        result[name] = value
    return result


def source_from_legacy_id(doc_id: str, paths: set[str]) -> str | None:
    for sep in ("::", "/"):
        base, marker, number = doc_id.rpartition(sep)
        if marker and number.isdecimal() and base in paths:
            return base
    return None


def classify_ids(
    vs: FAISS | None, known_paths: set[str]
) -> tuple[dict[str, list[str]], list[str]]:
    by_file: dict[str, list[str]] = {}
    unknown: list[str] = []
    if vs is None:
        return by_file, unknown
    for doc_id in vs.index_to_docstore_id.values():
        doc = vs.docstore.search(doc_id)
        src = doc.metadata.get("source_file")
        if not isinstance(src, str) or not src:
            src = source_from_legacy_id(doc_id, known_paths)
        if not src:
            unknown.append(doc_id)
        else:
            by_file.setdefault(src, []).append(doc_id)
    return by_file, unknown


def validate_registry(
    registry: dict[str, dict], by_file: dict[str, list[str]], unknown: list[str]
) -> set[str]:
    """Retorna arquivos inconsistentes (reindexar). IDs não atribuíveis exigem reconstrução."""
    if unknown:
        raise ValueError(f"{len(unknown)} chunks sem source_file/ID reconhecido")
    broken = set()
    for path in set(registry) | set(by_file):
        expected = registry.get(path, {}).get("num_chunks")
        actual = len(by_file.get(path, []))
        if expected != actual:
            broken.add(path)
    return broken


def load_generation(
    name: str, embeddings: NVIDIAEmbeddings
) -> tuple[FAISS | None, dict, Path]:
    if not name or Path(name).name != name or name in (".", ".."):
        raise ValueError("Nome de geração inválido")
    active = GENERATIONS / name
    snapshot_registry = read_registry(active / "registry.json")
    if (active / "empty.json").is_file():
        if has_index_files(active) or any(
            v["num_chunks"] for v in snapshot_registry.values()
        ):
            raise ValueError("Snapshot vazio inconsistente")
        return None, snapshot_registry, active
    vs = load_faiss(active, embeddings)
    by_file, unknown = classify_ids(vs, set(snapshot_registry))
    if validate_registry(snapshot_registry, by_file, unknown):
        raise ValueError("Snapshot inconsistente com seu registro")
    return vs, snapshot_registry, active


def load_state(
    embeddings: NVIDIAEmbeddings,
) -> tuple[FAISS | None, dict, bool, Path | None]:
    """Retorna (índice, registro, requer_limpeza_cache, geração_ativa)."""
    if CURRENT.exists():
        name = CURRENT.read_text(encoding="utf-8").strip()
        try:
            vs, registry, active = load_generation(name, embeddings)
            return vs, registry, False, active
        except Exception:
            log.exception("Geração ativa indisponível: %s", name)
            if not PREVIOUS.exists():
                raise RuntimeError("Sem geração anterior recuperável")
            prior_name = PREVIOUS.read_text(encoding="utf-8").strip()
            vs, registry, active = load_generation(prior_name, embeddings)
            write_text_atomic(CURRENT, prior_name + "\n")
            log.warning("Rollback concluído para geração %s", prior_name)
            return vs, registry, True, active

    return None, {}, True, None


def commit(
    vs: FAISS | None,
    registry: dict,
    source_ids: set[str],
    clear_all: bool,
    embeddings: NVIDIAEmbeddings,
) -> Path:
    name = uuid.uuid4().hex
    target = GENERATIONS / name
    target.mkdir(parents=True, exist_ok=False)
    if vs is not None:
        vs.save_local(str(target))
        check = load_faiss(target, embeddings)
        if check.index.ntotal != vs.index.ntotal:
            raise RuntimeError("Snapshot FAISS gravado com contagem incorreta")
    else:
        write_json_atomic(target / "empty.json", {"empty": True})
    write_json_atomic(target / "registry.json", registry)
    # Validar o snapshot inteiro, inclusive o mapeamento source_file/registry.
    validated, _, _ = load_generation(name, embeddings)
    if (validated is None) != (vs is None):
        raise RuntimeError("Snapshot gravado em estado inconsistente")
    write_json_atomic(
        target / "pending_cache.json",
        {
            "source_ids": sorted(source_ids),
            "clear_all": clear_all,
        },
    )
    # Só após validar que todos os dados estão completos, publicar nova geração.
    if CURRENT.exists():
        prior = CURRENT.read_text(encoding="utf-8").strip()
        write_text_atomic(PREVIOUS, prior + "\n")
    write_text_atomic(CURRENT, name + "\n")
    return target


def cleanup_old_generations() -> list[str]:
    """Remove diretórios de gerações antigas, preservando CURRENT e PREVIOUS."""
    if not GENERATIONS.is_dir():
        return []
    keep: set[str] = set()
    for pointer in (CURRENT, PREVIOUS):
        try:
            name = read_pointer(pointer)
            if name:
                keep.add(name)
        except ValueError:
            log.warning("Ponteiro inválido ignorado na limpeza: %s", pointer)
    if not keep:
        return []
    removed: list[str] = []
    for entry in sorted(GENERATIONS.iterdir()):
        if entry.name in keep:
            continue
        try:
            if entry.is_dir():
                shutil.rmtree(entry)
            else:
                entry.unlink(missing_ok=True)
            removed.append(entry.name)
        except OSError:
            log.warning("Falha ao remover geração antiga: %s", entry.name, exc_info=True)
    if removed:
        log.info("Gerações antigas removidas: %s", ", ".join(removed))
    return removed

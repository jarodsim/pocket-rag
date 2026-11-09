import hashlib
import json
import logging
import os
import shutil
import uuid
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from filelock import FileLock, Timeout
from langchain_community.document_loaders import UnstructuredMarkdownLoader
from langchain_community.vectorstores import FAISS
from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

DOCS_FOLDER = Path("docs")
INDEX_PATH = Path("faiss_index")
CACHE_PATH = Path("faiss_cache")
GENERATIONS = INDEX_PATH / "generations"
CURRENT = INDEX_PATH / "CURRENT"
PREVIOUS = INDEX_PATH / "PREVIOUS"
LOCK_PATH = Path(".ingest.lock")
CACHE_LOCK_PATH = Path(".faiss_cache.lock")
EMBEDDING_MODEL = "nvidia/nemotron-3-embed-1b"

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger("ingest")


def get_embeddings() -> NVIDIAEmbeddings:
    return NVIDIAEmbeddings(model=EMBEDDING_MODEL, api_key=os.getenv("NVIDIA_API_KEY"))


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


def split_markdown(path: Path) -> list:
    loader = UnstructuredMarkdownLoader(str(path), mode="single")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=512,
        chunk_overlap=50,
        separators=["\n\n", "\n", ".", " "],
    )
    return [
        c for c in splitter.split_documents(loader.load()) if c.page_content.strip()
    ]


def file_key(path: Path) -> str:
    return path.as_posix()


def make_chunk_ids(path: str, count: int) -> list[str]:
    return [f"{path}::{n}" for n in range(count)]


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


def has_index_files(folder: Path) -> bool:
    return (folder / "index.faiss").is_file() and (folder / "index.pkl").is_file()


def load_faiss(folder: Path, embeddings: NVIDIAEmbeddings) -> FAISS:
    if not has_index_files(folder):
        raise FileNotFoundError(f"Arquivos FAISS ausentes/incompletos em {folder}")
    vs = FAISS.load_local(str(folder), embeddings, allow_dangerous_deserialization=True)
    mapping = vs.index_to_docstore_id
    if len(mapping) != vs.index.ntotal or set(mapping) != set(range(vs.index.ntotal)):
        raise ValueError("FAISS: mapeamento de posições inconsistente")
    if len(set(mapping.values())) != len(mapping):
        raise ValueError("FAISS: IDs duplicados")
    for doc_id in mapping.values():
        if not hasattr(vs.docstore.search(doc_id), "metadata"):
            raise ValueError(f"FAISS: docstore não contém {doc_id!r}")
    return vs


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


def clear_cache() -> None:
    if CACHE_PATH.exists():
        quarantine = CACHE_PATH.with_name(
            f"{CACHE_PATH.name}.invalid-{uuid.uuid4().hex}"
        )
        CACHE_PATH.rename(quarantine)
        shutil.rmtree(quarantine)
        log.warning("Cache semântico descartado por reconstrução do índice")


def invalidate_cache(ids: set[str], clear_all: bool) -> None:
    if clear_all:
        clear_cache()
        return
    if not ids or not CACHE_PATH.exists():
        return
    if not has_index_files(CACHE_PATH):
        clear_cache()
        return
    try:
        cache = load_faiss(CACHE_PATH, get_embeddings())
        doomed = []
        for cache_id in cache.index_to_docstore_id.values():
            doc = cache.docstore.search(cache_id)
            sources = doc.metadata.get("sources_ids", [])
            if isinstance(sources, str):
                sources = [sources]
            if isinstance(sources, (list, tuple, set)) and ids.intersection(sources):
                doomed.append(cache_id)
        if not doomed:
            return
        cache.delete(ids=doomed)
        staged = CACHE_PATH.with_name(f"{CACHE_PATH.name}.new-{uuid.uuid4().hex}")
        backup = CACHE_PATH.with_name(f"{CACHE_PATH.name}.old-{uuid.uuid4().hex}")
        try:
            cache.save_local(str(staged))
            load_faiss(staged, get_embeddings())
            CACHE_PATH.rename(backup)
            try:
                staged.rename(CACHE_PATH)
            except BaseException:
                backup.rename(CACHE_PATH)
                raise
            shutil.rmtree(backup)
        finally:
            if staged.exists():
                shutil.rmtree(staged)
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
    with FileLock(str(CACHE_LOCK_PATH), timeout=60):
        invalidate_cache(set(work["source_ids"]), bool(work["clear_all"]))
    pending.unlink()
    log.info("Invalidação de cache da geração %s concluída", generation.name)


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


def main() -> None:
    try:
        with FileLock(str(LOCK_PATH), timeout=0):
            _run()
    except Timeout:
        raise SystemExit("Outra ingestão já está em execução.")


def _run() -> None:
    embeddings = get_embeddings()
    vs, registry, clear_all, active = load_state(embeddings)
    if active is not None:
        # Reexecuta operações posteriores ao commit que tenham sido interrompidas.
        apply_pending(active)

    files = {file_key(p): p for p in DOCS_FOLDER.rglob("*.md")}
    by_file, unknown = classify_ids(vs, set(files) | set(registry))
    try:
        broken = validate_registry(registry, by_file, unknown)
    except ValueError as exc:
        log.warning("Índice inconsistente (%s): reconstrução integral", exc)
        vs, registry, by_file = None, {}, {}
        broken = set(files)
        clear_all = True

    if vs is None:
        # O snapshot vazio é válido se não existirem chunks registrados.
        if any(entry["num_chunks"] for entry in registry.values()):
            registry = {}
            broken = set(files)

    # Ao migrar do formato legado, recriar chunks para adicionar source_file.
    if vs is not None and active is None:
        broken.update(files)

    removed = (set(registry) | set(by_file)) - set(files)
    changed = {
        path
        for path, fp in files.items()
        if path in broken
        or path not in registry
        or registry[path]["hash"] != sha256(fp)
    }
    if not changed and not removed and not clear_all and active is not None:
        log.info("Nenhuma alteração detectada")
        return

    # Coletar IDs ANTES de substituir chunks (também útil para IDs antigos /N).
    invalidated: set[str] = set()
    for path in sorted(changed | removed):
        old = by_file.get(path, [])
        invalidated.update(old)
        if old and vs is not None:
            vs.delete(ids=old)
        registry.pop(path, None)
        if path in removed:
            log.info("Removido: %s", path)

    for path in sorted(changed):
        fp = files[path]
        # Evitar registrar hash de conteúdo diferente do material carregado.
        hash_before = sha256(fp)
        chunks = split_markdown(fp)
        ids = make_chunk_ids(path, len(chunks))
        for idx, chunk in enumerate(chunks):
            chunk.metadata["source_file"] = path
            chunk.metadata["chunk_id"] = ids[idx]
        hash_after = sha256(fp)
        if hash_before != hash_after:
            raise RuntimeError(f"Arquivo alterado durante ingestão: {path}")
        if chunks:
            if vs is None:
                vs = FAISS.from_documents(chunks, embeddings, ids=ids)
            else:
                vs.add_documents(chunks, ids=ids)
        registry[path] = {"hash": hash_after, "num_chunks": len(chunks)}
        log.info("Indexado: %s (%s chunks)", path, len(chunks))

    new_active = commit(vs, registry, invalidated, clear_all, embeddings)
    log.info("Commit confirmado: %s", new_active.name)
    apply_pending(new_active)
    log.info("Ingestão concluída")


if __name__ == "__main__":
    main()

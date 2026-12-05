from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import io
import logging
from pathlib import Path
import random
import re
import shutil
import time
from typing import Any
import zipfile

from filelock import FileLock, Timeout
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)
import requests

from app.audit_log import audit_operation
from app.cache import apply_pending
from app.metrics import record, timed
import app.config as config
from app.config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    CHUNKER_VERSION,
    CURRENT,
    DOCS_FOLDER,
    GENERATIONS,
    LOCK_PATH,
    get_chunker_version,
    get_embeddings,
)
from app.storage import (
    classify_ids,
    cleanup_old_generations,
    commit,
    load_state,
    read_pointer,
    read_registry,
    sha256,
    validate_registry,
    write_text_atomic,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger("ingest")

_EMBED_DEFAULT_BATCH_SIZE = 50
_EMBED_MAX_RETRIES = 5
_EMBED_BASE_DELAY = 2.0
_EMBED_RATE_LIMIT_MIN_DELAY = 5.0
_EMBED_MAX_DELAY = 60.0
_RETRYABLE_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})
_NON_RETRYABLE_STATUS_CODES = frozenset({400, 401, 403, 404, 422})
_STATUS_CODE_RE = re.compile(r"\[(\d{3})\]|\bHTTP\s+(\d{3})\b")
_RETRYABLE_ERROR_MARKERS = (
    "429",
    "too many requests",
    "rate limit",
    "ratelimit",
    "capacity temporarily exceeded",
    "timed out",
    "timeout",
    "temporarily unavailable",
    "service unavailable",
    "bad gateway",
    "gateway timeout",
    "connection reset",
    "connection aborted",
)

_HEADER_SPLITTER = MarkdownHeaderTextSplitter(
    headers_to_split_on=[
        ("#", "h1"),
        ("##", "h2"),
        ("###", "h3"),
        ("####", "h4"),
    ],
    strip_headers=True,
)
_TEXT_SPLITTER = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    separators=["\n\n", "\n", ". ", " "],
)


def split_markdown(
    path: Path,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[Document]:
    text = path.read_text(encoding="utf-8")
    if not text.strip():
        return []
    sections = _HEADER_SPLITTER.split_text(text)
    if not sections:
        sections = [Document(page_content=text, metadata={})]
    if chunk_size is None or chunk_overlap is None:
        config.reload_runtime_config_if_changed()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE if chunk_size is None else int(chunk_size),
        chunk_overlap=(
            config.CHUNK_OVERLAP if chunk_overlap is None else int(chunk_overlap)
        ),
        separators=["\n\n", "\n", ". ", " "],
    )
    raw_chunks = splitter.split_documents(sections)
    chunks: list[Document] = []
    for chunk in raw_chunks:
        body = chunk.page_content.strip()
        if not body:
            continue
        headers = [
            str(chunk.metadata[k]).strip()
            for k in ("h1", "h2", "h3", "h4")
            if chunk.metadata.get(k)
        ]
        section = " > ".join(h for h in headers if h)
        if section:
            chunk.metadata["section"] = section
            prefix = f"[{section}]"
            if not body.startswith(prefix):
                body = f"{prefix}\n{body}"
        chunk.page_content = body
        chunks.append(chunk)
    return chunks


def file_key(path: Path) -> str:
    return path.as_posix()


def make_chunk_ids(path: str, count: int) -> list[str]:
    return [f"{path}::{n}" for n in range(count)]


def _parse_retry_after(value: str | None) -> float | None:
    if not value:
        return None
    raw = value.strip()
    if not raw:
        return None
    try:
        seconds = float(raw)
        return max(0.0, seconds)
    except ValueError:
        pass
    try:
        dt = parsedate_to_datetime(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        delta = (dt - datetime.now(timezone.utc)).total_seconds()
        return max(0.0, delta)
    except Exception:
        return None


def _extract_error_context(
    exc: BaseException,
    embeddings: Any,
) -> tuple[int | None, float | None]:
    response = getattr(exc, "response", None)
    if response is None:
        client = getattr(embeddings, "_client", None)
        last_resp = getattr(client, "last_response", None)
        if last_resp is not None and getattr(last_resp, "status_code", 200) >= 400:
            response = last_resp

    status_code: int | None = None
    retry_after: float | None = None
    if response is not None:
        raw_status = getattr(response, "status_code", None)
        if isinstance(raw_status, int):
            status_code = raw_status
        headers = getattr(response, "headers", None)
        if headers and hasattr(headers, "get"):
            retry_after = _parse_retry_after(headers.get("Retry-After"))

    if status_code is None:
        match = _STATUS_CODE_RE.search(str(exc))
        if match:
            code_str = match.group(1) or match.group(2)
            if code_str:
                status_code = int(code_str)

    return status_code, retry_after


def _is_retryable_embedding_error(
    exc: BaseException,
    status_code: int | None,
) -> bool:
    if isinstance(exc, (ValueError, TypeError, KeyError)):
        return False
    if status_code in _NON_RETRYABLE_STATUS_CODES:
        return False
    if status_code in _RETRYABLE_STATUS_CODES:
        return True
    if isinstance(
        exc,
        (
            requests.exceptions.Timeout,
            requests.exceptions.ConnectionError,
            TimeoutError,
            ConnectionError,
        ),
    ):
        return True
    msg = str(exc).lower()
    return any(marker in msg for marker in _RETRYABLE_ERROR_MARKERS)


def _compute_backoff_delay(
    attempt: int,
    status_code: int | None,
    retry_after: float | None,
    base_delay: float = _EMBED_BASE_DELAY,
    max_delay: float = _EMBED_MAX_DELAY,
) -> float:
    factor = 2 ** max(0, attempt - 1)
    effective_base = (
        max(base_delay, _EMBED_RATE_LIMIT_MIN_DELAY)
        if status_code == 429
        else base_delay
    )
    delay = effective_base * factor
    if retry_after is not None and retry_after > 0:
        delay = max(delay, retry_after)
    delay = min(max_delay, delay)
    jitter = random.uniform(0.1, max(0.25, min(2.0, delay * 0.2)))
    return round(min(max_delay, delay + jitter), 2)


def embed_documents_with_retry(
    embeddings: Any,
    texts: list[str],
    *,
    batch_size: int | None = None,
    max_retries: int = _EMBED_MAX_RETRIES,
    base_delay: float = _EMBED_BASE_DELAY,
    max_delay: float = _EMBED_MAX_DELAY,
) -> list[list[float]]:
    """Gera embeddings de todos os chunks em lotes otimizados com retry e exponential backoff."""
    if not texts:
        return []

    raw_batch_size = (
        batch_size
        if batch_size is not None
        else getattr(embeddings, "max_batch_size", _EMBED_DEFAULT_BATCH_SIZE)
    )
    effective_batch_size = max(1, int(raw_batch_size or _EMBED_DEFAULT_BATCH_SIZE))
    batches = [
        texts[i : i + effective_batch_size]
        for i in range(0, len(texts), effective_batch_size)
    ]
    total_batches = len(batches)
    log.info(
        "Gerando embeddings em lote: %s chunks em %s lote(s) (máx. %s/lote)",
        len(texts),
        total_batches,
        effective_batch_size,
    )

    all_vectors: list[list[float]] = []
    client = getattr(embeddings, "_client", None)

    for batch_idx, batch in enumerate(batches, start=1):
        attempt = 0
        while True:
            if client is not None and hasattr(client, "last_response"):
                client.last_response = None
            batch_started = time.perf_counter()
            try:
                batch_vectors = embeddings.embed_documents(batch)
                if not isinstance(batch_vectors, list) or len(batch_vectors) != len(
                    batch
                ):
                    raise RuntimeError(
                        f"Retorno inválido de embeddings no lote {batch_idx}/{total_batches}: "
                        f"esperado {len(batch)} vetores, recebido "
                        f"{len(batch_vectors) if isinstance(batch_vectors, list) else type(batch_vectors).__name__}"
                    )
                if any(not isinstance(vec, list) or not vec for vec in batch_vectors):
                    raise RuntimeError(
                        f"Vetor de embedding vazio/inválido no lote {batch_idx}/{total_batches}"
                    )
                all_vectors.extend(batch_vectors)
                record(
                    "embed.batch",
                    (time.perf_counter() - batch_started) * 1000,
                    chunks=len(batch),
                    attempt=attempt + 1,
                )
                break
            except Exception as exc:
                status_code, retry_after = _extract_error_context(exc, embeddings)
                record(
                    "embed.batch",
                    (time.perf_counter() - batch_started) * 1000,
                    ok=False,
                    chunks=len(batch),
                    attempt=attempt + 1,
                    status_code=status_code,
                    error=type(exc).__name__,
                )
                if attempt >= max_retries or not _is_retryable_embedding_error(
                    exc, status_code
                ):
                    log.error(
                        "Falha definitiva ao gerar embeddings no lote %s/%s (tentativa %s/%s, status=%s): %s",
                        batch_idx,
                        total_batches,
                        attempt + 1,
                        max_retries + 1,
                        status_code,
                        exc,
                    )
                    raise
                attempt += 1
                delay = _compute_backoff_delay(
                    attempt=attempt,
                    status_code=status_code,
                    retry_after=retry_after,
                    base_delay=base_delay,
                    max_delay=max_delay,
                )
                log.warning(
                    "Erro transitório no lote %s/%s de embeddings (tentativa %s/%s, status=%s). "
                    "Aguardando %.2fs antes de tentar novamente: %s",
                    batch_idx,
                    total_batches,
                    attempt,
                    max_retries,
                    status_code or "N/A",
                    delay,
                    exc,
                )
                time.sleep(delay)

    if len(all_vectors) != len(texts):
        raise RuntimeError(
            f"Contagem total de embeddings divergente: {len(all_vectors)} != {len(texts)}"
        )
    return all_vectors


def _run() -> None:
    with timed("ingest") as stats:
        _run_impl(stats)


def _run_impl(stats: dict[str, Any]) -> None:
    config.reload_runtime_config_if_changed()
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

    chunker_version = get_chunker_version()
    removed = (set(registry) | set(by_file)) - set(files)
    changed = {
        path
        for path, fp in files.items()
        if path in broken
        or path not in registry
        or registry[path]["hash"] != sha256(fp)
        or registry[path].get("chunker") != chunker_version
    }
    stats.update(
        changed=len(changed),
        removed=len(removed),
        clear_all=bool(clear_all),
        noop=False,
    )
    if not changed and not removed and not clear_all and active is not None:
        stats["noop"] = True
        cleanup_old_generations()
        log.info("Nenhuma alteração detectada")
        return

    # 1. Ler, dividir e validar todos os arquivos alterados antes de chamar a API ou mutar o índice.
    prepared_files: list[tuple[str, str, int]] = []
    all_chunks: list[Document] = []
    all_ids: list[str] = []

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
        prepared_files.append((path, hash_after, len(chunks)))
        all_chunks.extend(chunks)
        all_ids.extend(ids)

    # 2. Gerar os embeddings de todos os arquivos alterados de uma só vez (com retry/backoff)
    #    antes de modificar o índice FAISS em memória.
    vectors: list[list[float]] = []
    if all_chunks:
        texts = [chunk.page_content for chunk in all_chunks]
        stats["chunks"] = len(texts)
        with timed("embed.documents", chunks=len(texts)):
            vectors = embed_documents_with_retry(embeddings, texts)
        # Garantir que nenhum arquivo foi modificado no disco enquanto aguardava a rede/backoff.
        for path, expected_hash, _ in prepared_files:
            if sha256(files[path]) != expected_hash:
                raise RuntimeError(f"Arquivo alterado durante ingestão: {path}")

    # 3. Coletar e remover IDs antigos ANTES de substituir chunks (também útil para IDs antigos /N).
    invalidated: set[str] = set()
    for path in sorted(changed | removed):
        old = by_file.get(path, [])
        invalidated.update(old)
        if old and vs is not None:
            vs.delete(ids=old)
        registry.pop(path, None)
        if path in removed:
            log.info("Removido: %s", path)

    # 4. Inserir todos os novos vetores no FAISS em uma única operação e atualizar o registro.
    if all_chunks:
        texts = [chunk.page_content for chunk in all_chunks]
        metadatas = [chunk.metadata for chunk in all_chunks]
        text_embeddings = list(zip(texts, vectors, strict=True))
        if vs is None or (vs.index.ntotal == 0 and len(vectors[0]) != vs.index.d):
            vs = FAISS.from_embeddings(
                text_embeddings=text_embeddings,
                embedding=embeddings,
                metadatas=metadatas,
                ids=all_ids,
            )
        else:
            vs.add_embeddings(
                text_embeddings=text_embeddings,
                metadatas=metadatas,
                ids=all_ids,
            )

    for path, file_hash, num_chunks in prepared_files:
        registry[path] = {
            "hash": file_hash,
            "num_chunks": num_chunks,
            "chunker": chunker_version,
        }
        log.info("Indexado: %s (%s chunks)", path, num_chunks)

    if vs is not None and vs.index.ntotal == 0:
        vs = None

    with timed("ingest.commit"):
        new_active = commit(vs, registry, invalidated, clear_all, embeddings)
    log.info("Commit confirmado: %s", new_active.name)
    apply_pending(new_active)
    cleanup_old_generations()
    log.info("Ingestão concluída")


_MAX_IMPORT_FILE_BYTES = 25 * 1024 * 1024
_MAX_IMPORT_TOTAL_BYTES = 100 * 1024 * 1024
_MAX_ZIP_FILES = 500


def _load_active_registry() -> dict[str, dict[str, Any]]:
    try:
        if CURRENT.is_file():
            gen = read_pointer(CURRENT)
            if gen:
                reg_path = GENERATIONS / gen / "registry.json"
                if reg_path.is_file():
                    return read_registry(reg_path)
    except Exception:
        log.warning("Não foi possível ler registry ativo para listagem", exc_info=True)
    return {}


def count_documents() -> int:
    if not DOCS_FOLDER.is_dir():
        return 0
    return sum(1 for _ in DOCS_FOLDER.rglob("*.md"))


def list_documents() -> dict[str, Any]:
    DOCS_FOLDER.mkdir(parents=True, exist_ok=True)
    registry = _load_active_registry()
    chunker_version = get_chunker_version()

    md_files = sorted(
        DOCS_FOLDER.rglob("*.md"),
        key=lambda p: p.relative_to(DOCS_FOLDER).as_posix().lower(),
    )
    items: list[dict[str, Any]] = []
    folders: set[str] = set()

    for p in md_files:
        if not p.is_file():
            continue
        key = file_key(p)
        rel_path = p.relative_to(DOCS_FOLDER).as_posix()
        folder = (
            ""
            if p.parent == DOCS_FOLDER
            else p.parent.relative_to(DOCS_FOLDER).as_posix()
        )
        if folder:
            folders.add(folder)
        stat = p.stat()
        reg_entry = registry.get(key)
        file_hash = sha256(p)
        indexed = reg_entry is not None
        up_to_date = (
            reg_entry is not None
            and reg_entry.get("hash") == file_hash
            and reg_entry.get("chunker") == chunker_version
        )
        chunks = int(reg_entry.get("num_chunks", 0)) if reg_entry is not None else 0
        items.append(
            {
                "path": rel_path,
                "source_key": key,
                "name": p.name,
                "folder": folder,
                "size_bytes": stat.st_size,
                "modified_at": round(stat.st_mtime, 2),
                "indexed": indexed,
                "up_to_date": up_to_date,
                "chunks": chunks,
            }
        )

    return {
        "documents": items,
        "folders": sorted(folders, key=str.lower),
        "total_files": len(items),
        "indexed_files": sum(1 for d in items if d["indexed"]),
        "total_chunks": sum(d["chunks"] for d in items),
    }


def _sanitize_rel_doc_path(raw_path: str, *, allow_empty: bool = False) -> Path:
    cleaned = (raw_path or "").replace("\\", "/").strip().strip("/")
    if not cleaned:
        if allow_empty:
            return Path()
        raise ValueError("Caminho de documento vazio.")

    parts: list[str] = []
    for part in cleaned.split("/"):
        seg = part.strip()
        if not seg or seg == ".":
            continue
        if (
            seg == ".."
            or seg.startswith(".")
            or seg == "__MACOSX"
            or "::" in seg
            or (len(seg) >= 2 and seg[1] == ":")
            or "\x00" in seg
        ):
            raise ValueError(f"Caminho inválido: {raw_path!r}")
        parts.append(seg)

    if not parts:
        if allow_empty:
            return Path()
        raise ValueError("Caminho de documento vazio.")

    rel = Path(*parts)
    docs_root = DOCS_FOLDER.resolve()
    resolved = (docs_root / rel).resolve()
    if not resolved.is_relative_to(docs_root) or resolved == docs_root:
        raise ValueError(f"Caminho fora de docs/ não permitido: {raw_path!r}")
    return rel


def _decode_markdown_bytes(raw: bytes, filename: str) -> str:
    if len(raw) > _MAX_IMPORT_FILE_BYTES:
        raise ValueError(
            f"O arquivo '{filename}' excede o limite de {_MAX_IMPORT_FILE_BYTES // (1024 * 1024)} MB."
        )
    if b"\x00" in raw:
        raise ValueError(f"O arquivo '{filename}' parece ser binário e não Markdown.")
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        try:
            text = raw.decode("cp1252")
        except UnicodeDecodeError as exc:
            raise ValueError(
                f"Não foi possível decodificar o texto do arquivo '{filename}'."
            ) from exc
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _decode_zip_filename(info: zipfile.ZipInfo) -> str:
    name = info.filename
    if not (info.flag_bits & 0x800):
        try:
            name = name.encode("cp437").decode("utf-8")
        except UnicodeError:
            pass
    return name


def save_imported_documents(
    uploads: list[tuple[str, bytes]],
    *,
    subpath: str = "",
    overwrite: bool = True,
) -> list[str]:
    if not uploads:
        raise ValueError("Nenhum arquivo foi enviado.")

    DOCS_FOLDER.mkdir(parents=True, exist_ok=True)
    base_subpath = _sanitize_rel_doc_path(subpath, allow_empty=True)
    total_bytes = 0
    to_write: dict[Path, str] = {}

    for raw_filename, raw_bytes in uploads:
        fname = (raw_filename or "").strip()
        if not fname:
            raise ValueError("Arquivo sem nome recebido no upload.")
        lower_name = fname.lower()

        if lower_name.endswith((".md", ".markdown")):
            total_bytes += len(raw_bytes)
            if total_bytes > _MAX_IMPORT_TOTAL_BYTES:
                raise ValueError("O tamanho total dos arquivos excede o limite de 100 MB.")
            rel = _sanitize_rel_doc_path(fname)
            if rel.suffix.lower() == ".markdown":
                rel = rel.with_suffix(".md")
            target_rel = base_subpath / rel if base_subpath.parts else rel
            text = _decode_markdown_bytes(raw_bytes, fname)
            to_write[target_rel] = text

        elif lower_name.endswith(".zip"):
            try:
                zf = zipfile.ZipFile(io.BytesIO(raw_bytes))
            except zipfile.BadZipFile as exc:
                raise ValueError(f"Arquivo ZIP inválido ou corrompido: {fname}") from exc

            extracted_in_zip = 0
            with zf:
                infos = zf.infolist()
                if len(infos) > _MAX_ZIP_FILES:
                    raise ValueError(
                        f"O pacote ZIP '{fname}' contém arquivos demais (máximo {_MAX_ZIP_FILES})."
                    )
                for info in infos:
                    if info.is_dir():
                        continue
                    entry_name = _decode_zip_filename(info).replace("\\", "/").strip("/")
                    if not entry_name:
                        continue
                    raw_parts = [p.strip() for p in entry_name.split("/") if p.strip() and p.strip() != "."]
                    if not raw_parts:
                        continue
                    if any(p == ".." or "::" in p or (len(p) >= 2 and p[1] == ":") or "\x00" in p for p in raw_parts):
                        raise ValueError(f"Caminho inválido dentro do ZIP '{fname}': {entry_name}")
                    # Ignora artefatos de sistema (__MACOSX, .DS_Store, arquivos ocultos) e metadados não-Markdown
                    if any(p == "__MACOSX" or p.startswith(".") for p in raw_parts):
                        continue
                    if not raw_parts[-1].lower().endswith((".md", ".markdown")):
                        continue

                    if info.file_size > _MAX_IMPORT_FILE_BYTES:
                        raise ValueError(
                            f"O arquivo '{entry_name}' no ZIP excede {_MAX_IMPORT_FILE_BYTES // (1024 * 1024)} MB."
                        )
                    total_bytes += info.file_size
                    if total_bytes > _MAX_IMPORT_TOTAL_BYTES:
                        raise ValueError("O tamanho total descompactado excede o limite de 100 MB.")

                    entry_rel = _sanitize_rel_doc_path("/".join(raw_parts))
                    if entry_rel.suffix.lower() == ".markdown":
                        entry_rel = entry_rel.with_suffix(".md")
                    target_rel = base_subpath / entry_rel if base_subpath.parts else entry_rel
                    entry_bytes = zf.read(info)
                    text = _decode_markdown_bytes(entry_bytes, entry_name)
                    to_write[target_rel] = text
                    extracted_in_zip += 1

            if extracted_in_zip == 0:
                raise ValueError(
                    f"Nenhum documento Markdown (.md) foi encontrado dentro do pacote ZIP '{fname}'."
                )
        else:
            raise ValueError(
                f"Formato não suportado ('{fname}'). Envie arquivos Markdown (.md) ou pacotes .zip."
            )

    if not to_write:
        raise ValueError("Nenhum documento Markdown (.md) válido foi encontrado para importar.")

    if not overwrite:
        for target_rel in to_write:
            if (DOCS_FOLDER / target_rel).exists():
                raise ValueError(
                    f"O documento '{target_rel.as_posix()}' já existe em docs/. Marque a opção de sobrescrever se desejar substituí-lo."
                )

    saved_paths: list[str] = []
    for target_rel, content in sorted(to_write.items(), key=lambda item: item[0].as_posix()):
        dest = DOCS_FOLDER / target_rel
        write_text_atomic(dest, content)
        saved_paths.append(target_rel.as_posix())
        log.info("Documento importado: %s (%s bytes)", dest.as_posix(), len(content.encode("utf-8")))

    return saved_paths


def read_document_content(raw_path: str) -> dict[str, Any]:
    rel = _sanitize_rel_doc_path(raw_path)
    target = (DOCS_FOLDER / rel).resolve()
    if not target.is_file() or target.suffix.lower() != ".md":
        raise FileNotFoundError(f"Documento não encontrado: {rel.as_posix()}")
    content = target.read_text(encoding="utf-8")
    stat = target.stat()
    return {
        "path": rel.as_posix(),
        "name": target.name,
        "size_bytes": stat.st_size,
        "content": content,
    }


def _cleanup_empty_dirs(root: Path) -> None:
    if not root.is_dir():
        return
    for dirpath in sorted(
        (p for p in root.rglob("*") if p.is_dir()),
        key=lambda p: len(p.parts),
        reverse=True,
    ):
        if not any(dirpath.rglob("*.md")):
            shutil.rmtree(dirpath, ignore_errors=True)


def delete_document_target(raw_path: str) -> tuple[str, int]:
    rel = _sanitize_rel_doc_path(raw_path)
    target = (DOCS_FOLDER / rel).resolve()
    if not target.exists():
        raise FileNotFoundError(f"Documento ou pasta não encontrado: {rel.as_posix()}")

    if target.is_file():
        if target.suffix.lower() != ".md":
            raise ValueError("Apenas documentos Markdown (.md) podem ser removidos.")
        target.unlink()
        deleted_count = 1
    elif target.is_dir():
        deleted_count = sum(1 for _ in target.rglob("*.md"))
        shutil.rmtree(target)
    else:
        raise ValueError(f"Alvo inválido para exclusão: {rel.as_posix()}")

    _cleanup_empty_dirs(DOCS_FOLDER)
    log.info("Removido de docs/: %s (%s arquivo(s) .md)", rel.as_posix(), deleted_count)
    return rel.as_posix(), deleted_count


def main() -> None:
    with audit_operation(
        "ingest",
        "ingest.cli",
        actor={"role": "system", "transport": "cli"},
    ) as audit:
        try:
            with FileLock(str(LOCK_PATH), timeout=0):
                _run()
            audit["details"]["docs_count"] = count_documents()
        except Timeout:
            audit["details"]["reason"] = "lock_timeout"
            raise SystemExit("Outra ingestão já está em execução.")


if __name__ == "__main__":
    main()

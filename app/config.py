import json
import logging
import os
from pathlib import Path
import threading
from typing import Any
import uuid

from filelock import FileLock
import requests
from dotenv import load_dotenv
from langchain_cloudflare import ChatCloudflareWorkersAI
from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings

if os.getenv("PYTHON_DOTENV_DISABLED") != "1":
    load_dotenv()
log = logging.getLogger(__name__)

DOCS_FOLDER = Path(os.getenv("DOCS_FOLDER", "docs"))
INDEX_PATH = Path(os.getenv("INDEX_PATH", "faiss_index"))
CACHE_PATH = Path(os.getenv("CACHE_PATH", "faiss_cache"))
GENERATIONS = INDEX_PATH / "generations"
CURRENT = INDEX_PATH / "CURRENT"
PREVIOUS = INDEX_PATH / "PREVIOUS"
LOCK_PATH = Path(os.getenv("LOCK_PATH", ".ingest.lock"))
CACHE_LOCK_PATH = Path(os.getenv("CACHE_LOCK_PATH", ".faiss_cache.lock"))
METRICS_PATH = Path(os.getenv("METRICS_PATH", "metrics"))
AUDIT_LOG_PATH = Path(os.getenv("AUDIT_LOG_PATH", "audit_logs"))
RUNTIME_CONFIG_PATH = Path(
    os.getenv("RUNTIME_CONFIG_PATH", "rag_runtime/runtime_config.json")
)
ENV_PATH = Path(".env")
CHUNKER_VERSION = "md-header-v1"

CONFIG_KEYS = (
    "CACHE_ENABLED",
    "CACHE_DISTANCE_THRESHOLD",
    "CACHE_TTL_SECONDS",
    "CACHE_CLEANUP_INTERVAL",
    "CACHE_FLUSH_BATCH_SIZE",
    "CACHE_FLUSH_INTERVAL",
    "RERANK_TOP_N",
    "RERANK_SCORE_THRESHOLD",
    "RERANK_MODEL",
    "HYBRID_SEARCH_K",
    "RRF_K",
    "CHAT_TEMPERATURE",
    "CHAT_MAX_TOKENS",
    "CHAT_MODEL",
    "RAG_LANGUAGE",
    "RAG_PROMPT_TEMPLATE",
    "BM25_STOPWORDS",
    "CHUNK_SIZE",
    "CHUNK_OVERLAP",
    "EMBEDDING_MODEL",
)

REQUIRED_ENV_KEYS = (
    "CHAT_TEMPERATURE",
    "RAG_LANGUAGE",
    "BM25_STOPWORDS",
    "RERANK_TOP_N",
    "RERANK_SCORE_THRESHOLD",
    "HYBRID_SEARCH_K",
    "RRF_K",
    "CHUNK_SIZE",
    "CHUNK_OVERLAP",
    "CACHE_ENABLED",
    "CACHE_DISTANCE_THRESHOLD",
    "CACHE_TTL_SECONDS",
    "CACHE_CLEANUP_INTERVAL",
    "CACHE_FLUSH_BATCH_SIZE",
    "CACHE_FLUSH_INTERVAL",
    "METRICS_ENABLED",
    "METRICS_RETENTION_DAYS",
)

_RAG_LANGUAGE_ALIASES = {
    "pt": "pt",
    "pt-br": "pt",
    "pt_br": "pt",
    "portuguese": "pt",
    "en": "en",
    "en-us": "en",
    "en_us": "en",
    "en-gb": "en",
    "english": "en",
    "auto": "auto",
}
_VALID_STOPWORD_LANGS = frozenset({"pt", "en"})


def _parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        norm = value.strip().lower()
        if norm in ("1", "true", "yes", "on", "sim"):
            return True
        if norm in ("0", "false", "no", "off", "nao", "não"):
            return False
    raise ValueError(f"Valor booleano inválido: {value!r}")


def normalize_rag_language(value: Any) -> str:
    norm = str(value).strip().lower()
    if norm in _RAG_LANGUAGE_ALIASES:
        return _RAG_LANGUAGE_ALIASES[norm]
    raise ValueError(
        f"RAG_LANGUAGE inválido: {value!r} (use 'pt', 'en' ou 'auto')"
    )


def normalize_bm25_stopwords(value: Any) -> str:
    norm = str(value).strip().lower()
    if norm in ("", "auto"):
        return "auto"
    if norm in ("none", "off", "false", "0"):
        return "none"
    if norm in ("both", "all"):
        return "pt,en"
    parts = [p.strip() for p in norm.replace("+", ",").replace(" ", ",").split(",") if p.strip()]
    canonical: list[str] = []
    for part in parts:
        mapped = _RAG_LANGUAGE_ALIASES.get(part, part)
        if mapped not in _VALID_STOPWORD_LANGS:
            raise ValueError(
                f"BM25_STOPWORDS inválido: {value!r} (use 'auto', 'pt', 'en', 'pt,en' ou 'none')"
            )
        if mapped not in canonical:
            canonical.append(mapped)
    if not canonical:
        return "auto"
    # Keep deterministic canonical order: pt before en.
    ordered = [lang for lang in ("pt", "en") if lang in canonical]
    return ",".join(ordered)


def _require_env_values() -> dict[str, str]:
    missing = [key for key in REQUIRED_ENV_KEYS if not os.getenv(key, "").strip()]
    if missing:
        raise ValueError(
            "Configurações obrigatórias ausentes no ambiente/.env: "
            + ", ".join(missing)
            + ". Copie .env.example para .env e defina esses valores."
        )
    return {key: os.getenv(key, "").strip() for key in REQUIRED_ENV_KEYS}


_RAW_ENV = _require_env_values()

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "").strip()
CHAT_MODEL = os.getenv("CHAT_MODEL", "").strip()
RERANK_MODEL = os.getenv("RERANK_MODEL", "").strip()
RERANK_BASE_URL = os.getenv("RERANK_BASE_URL", "").strip()
RAG_PROMPT_TEMPLATE = os.getenv("RAG_PROMPT_TEMPLATE", "").strip()

CHAT_TEMPERATURE = float(_RAW_ENV["CHAT_TEMPERATURE"])
CHAT_MAX_TOKENS = int(os.getenv("CHAT_MAX_TOKENS", "2048").strip() or "2048")
RAG_LANGUAGE = normalize_rag_language(_RAW_ENV["RAG_LANGUAGE"])
BM25_STOPWORDS = normalize_bm25_stopwords(_RAW_ENV["BM25_STOPWORDS"])
RERANK_TOP_N = int(_RAW_ENV["RERANK_TOP_N"])
RERANK_SCORE_THRESHOLD = float(_RAW_ENV["RERANK_SCORE_THRESHOLD"])
HYBRID_SEARCH_K = int(_RAW_ENV["HYBRID_SEARCH_K"])
RRF_K = int(_RAW_ENV["RRF_K"])

CHUNK_SIZE = int(_RAW_ENV["CHUNK_SIZE"])
CHUNK_OVERLAP = int(_RAW_ENV["CHUNK_OVERLAP"])

CACHE_ENABLED = _parse_bool(_RAW_ENV["CACHE_ENABLED"])
CACHE_DISTANCE_THRESHOLD = float(_RAW_ENV["CACHE_DISTANCE_THRESHOLD"])
CACHE_TTL_SECONDS = int(_RAW_ENV["CACHE_TTL_SECONDS"])
CACHE_CLEANUP_INTERVAL = int(_RAW_ENV["CACHE_CLEANUP_INTERVAL"])
CACHE_FLUSH_BATCH_SIZE = int(_RAW_ENV["CACHE_FLUSH_BATCH_SIZE"])
CACHE_FLUSH_INTERVAL = float(_RAW_ENV["CACHE_FLUSH_INTERVAL"])

METRICS_ENABLED = _parse_bool(_RAW_ENV["METRICS_ENABLED"])
METRICS_RETENTION_DAYS = int(_RAW_ENV["METRICS_RETENTION_DAYS"])
if METRICS_RETENTION_DAYS < 0:
    raise ValueError("METRICS_RETENTION_DAYS deve ser maior ou igual a 0")
AUDIT_LOG_ENABLED = _parse_bool(os.getenv("AUDIT_LOG_ENABLED", "true"))

if RAG_PROMPT_TEMPLATE and (
    "{context}" not in RAG_PROMPT_TEMPLATE or "{question}" not in RAG_PROMPT_TEMPLATE
):
    raise ValueError(
        "RAG_PROMPT_TEMPLATE deve conter os placeholders {context} e {question}"
    )

_CONFIG_LOCK = threading.RLock()
_DEFAULTS: dict[str, Any] = {key: globals()[key] for key in CONFIG_KEYS}
_RUNTIME_CONFIG_STATE: tuple[Path, tuple[int, int, int] | None] | None = None
_RUNTIME_CONFIG_GENERATION: int = 0


def validate_and_normalize_config(
    updates: dict[str, Any],
    base: dict[str, Any] | None = None,
) -> dict[str, Any]:
    merged = dict(get_runtime_config() if base is None else base)
    for key, raw in (updates or {}).items():
        if key not in CONFIG_KEYS or raw is None:
            continue
        if key == "CACHE_ENABLED":
            merged[key] = _parse_bool(raw)
        elif key == "CACHE_DISTANCE_THRESHOLD":
            val = float(raw)
            if val < 0.0 or val > 10.0:
                raise ValueError("CACHE_DISTANCE_THRESHOLD deve estar entre 0.0 e 10.0")
            merged[key] = round(val, 4)
        elif key == "CACHE_TTL_SECONDS":
            val = int(raw)
            if val < 1 or val > 604800:
                raise ValueError("CACHE_TTL_SECONDS deve estar entre 1 e 604800")
            merged[key] = val
        elif key == "CACHE_CLEANUP_INTERVAL":
            val = int(raw)
            if val < 1 or val > 86400:
                raise ValueError("CACHE_CLEANUP_INTERVAL deve estar entre 1 e 86400")
            merged[key] = val
        elif key == "CACHE_FLUSH_BATCH_SIZE":
            val = int(raw)
            if val < 1 or val > 1000:
                raise ValueError("CACHE_FLUSH_BATCH_SIZE deve estar entre 1 e 1000")
            merged[key] = val
        elif key == "CACHE_FLUSH_INTERVAL":
            val = float(raw)
            if val < 0.0 or val > 86400.0:
                raise ValueError("CACHE_FLUSH_INTERVAL deve estar entre 0.0 e 86400.0")
            merged[key] = round(val, 2)
        elif key == "RERANK_TOP_N":
            val = int(raw)
            if val < 1 or val > 100:
                raise ValueError("RERANK_TOP_N deve estar entre 1 e 100")
            merged[key] = val
        elif key == "RERANK_SCORE_THRESHOLD":
            val = float(raw)
            if val < -100.0 or val > 100.0:
                raise ValueError("RERANK_SCORE_THRESHOLD deve estar entre -100.0 e 100.0")
            merged[key] = round(val, 4)
        elif key == "HYBRID_SEARCH_K":
            val = int(raw)
            if val < 1 or val > 100:
                raise ValueError("HYBRID_SEARCH_K deve estar entre 1 e 100")
            merged[key] = val
        elif key == "RRF_K":
            val = int(raw)
            if val < 1 or val > 500:
                raise ValueError("RRF_K deve estar entre 1 e 500")
            merged[key] = val
        elif key == "CHAT_TEMPERATURE":
            val = float(raw)
            if val < 0.0 or val > 2.0:
                raise ValueError("CHAT_TEMPERATURE deve estar entre 0.0 e 2.0")
            merged[key] = round(val, 4)
        elif key == "CHAT_MAX_TOKENS":
            if isinstance(raw, bool):
                raise ValueError("CHAT_MAX_TOKENS deve estar entre 1 e 32768")
            val = int(raw)
            if val < 1 or val > 32768:
                raise ValueError("CHAT_MAX_TOKENS deve estar entre 1 e 32768")
            merged[key] = val
        elif key == "CHUNK_SIZE":
            val = int(raw)
            if val < 50 or val > 10000:
                raise ValueError("CHUNK_SIZE deve estar entre 50 e 10000")
            merged[key] = val
        elif key == "CHUNK_OVERLAP":
            val = int(raw)
            if val < 0 or val > 5000:
                raise ValueError("CHUNK_OVERLAP deve estar entre 0 e 5000")
            merged[key] = val
        elif key in ("CHAT_MODEL", "EMBEDDING_MODEL"):
            val = str(raw).strip()
            if not val:
                raise ValueError(f"{key} não pode ser vazio")
            merged[key] = val
        elif key == "RERANK_MODEL":
            merged[key] = str(raw).strip()
        elif key == "RAG_LANGUAGE":
            merged[key] = normalize_rag_language(raw)
        elif key == "BM25_STOPWORDS":
            merged[key] = normalize_bm25_stopwords(raw)
        elif key == "RAG_PROMPT_TEMPLATE":
            val = str(raw).strip()
            if val and ("{context}" not in val or "{question}" not in val):
                raise ValueError(
                    "RAG_PROMPT_TEMPLATE deve conter os placeholders {context} e {question}"
                )
            merged[key] = val

    if merged["CHUNK_OVERLAP"] >= merged["CHUNK_SIZE"]:
        raise ValueError("CHUNK_OVERLAP deve ser menor que CHUNK_SIZE")
    return merged


def _runtime_config_signature(path: Path) -> tuple[int, int, int] | None:
    try:
        st = path.stat()
    except FileNotFoundError:
        return None
    return (st.st_ino, st.st_mtime_ns, st.st_size)


def _runtime_config_lock(path: Path) -> FileLock:
    lock_path = path.with_name(f".{path.name}.lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    return FileLock(str(lock_path), timeout=30)


def _persist_runtime_overrides_locked(
    current: dict[str, Any], path: Path
) -> None:
    global _RUNTIME_CONFIG_STATE
    overrides = {
        key: current[key]
        for key in CONFIG_KEYS
        if current[key] != _DEFAULTS[key]
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(overrides, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with tmp.open("w", encoding="utf-8") as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    _RUNTIME_CONFIG_STATE = (path.resolve(), _runtime_config_signature(path))


def get_runtime_config_generation() -> int:
    with _CONFIG_LOCK:
        return _RUNTIME_CONFIG_GENERATION


def reload_runtime_config_if_changed(
    config_path: Path | None = None,
) -> bool:
    """Recarrega overrides compartilhados se runtime_config.json mudou no disco."""
    global _RUNTIME_CONFIG_STATE, _RUNTIME_CONFIG_GENERATION
    with _CONFIG_LOCK:
        path = RUNTIME_CONFIG_PATH if config_path is None else Path(config_path)
        resolved = path.resolve()
        sig = _runtime_config_signature(path)
        if _RUNTIME_CONFIG_STATE == (resolved, sig):
            return False

        if sig is None:
            changed = any(globals()[k] != _DEFAULTS[k] for k in CONFIG_KEYS)
            for key, value in _DEFAULTS.items():
                globals()[key] = value
            _RUNTIME_CONFIG_STATE = (resolved, None)
            if changed:
                _RUNTIME_CONFIG_GENERATION += 1
            return changed

        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                raise ValueError("runtime_config.json deve conter um objeto JSON")
            validated = validate_and_normalize_config(raw, base=_DEFAULTS)
        except FileNotFoundError:
            return False
        except Exception:
            log.warning(
                "Falha ao ler overrides de runtime em %s; mantendo configuração atual",
                path,
                exc_info=True,
            )
            _RUNTIME_CONFIG_STATE = (resolved, sig)
            return False

        changed = any(globals()[k] != validated[k] for k in CONFIG_KEYS)
        for key, value in validated.items():
            globals()[key] = value
        _RUNTIME_CONFIG_STATE = (resolved, sig)
        if changed:
            _RUNTIME_CONFIG_GENERATION += 1
        return changed


def get_runtime_config() -> dict[str, Any]:
    with _CONFIG_LOCK:
        reload_runtime_config_if_changed()
        return {key: globals()[key] for key in CONFIG_KEYS}


def get_default_config() -> dict[str, Any]:
    return dict(_DEFAULTS)


def update_runtime_config(
    updates: dict[str, Any],
    *,
    persist: bool = True,
    config_path: Path | None = None,
) -> dict[str, Any]:
    global _RUNTIME_CONFIG_GENERATION
    with _CONFIG_LOCK:
        path = RUNTIME_CONFIG_PATH if config_path is None else Path(config_path)
        if persist:
            with _runtime_config_lock(path):
                reload_runtime_config_if_changed(path)
                base = {key: globals()[key] for key in CONFIG_KEYS}
                validated = validate_and_normalize_config(updates, base=base)
                changed = any(globals()[k] != validated[k] for k in CONFIG_KEYS)
                for key, value in validated.items():
                    globals()[key] = value
                _persist_runtime_overrides_locked(validated, path)
                if changed:
                    _RUNTIME_CONFIG_GENERATION += 1
                return dict(validated)

        reload_runtime_config_if_changed(path)
        base = {key: globals()[key] for key in CONFIG_KEYS}
        validated = validate_and_normalize_config(updates, base=base)
        changed = any(globals()[k] != validated[k] for k in CONFIG_KEYS)
        for key, value in validated.items():
            globals()[key] = value
        if changed:
            _RUNTIME_CONFIG_GENERATION += 1
        return dict(validated)


def reset_runtime_config(
    *,
    persist: bool = True,
    config_path: Path | None = None,
) -> dict[str, Any]:
    global _RUNTIME_CONFIG_STATE, _RUNTIME_CONFIG_GENERATION
    with _CONFIG_LOCK:
        path = RUNTIME_CONFIG_PATH if config_path is None else Path(config_path)
        if persist:
            with _runtime_config_lock(path):
                changed = any(globals()[k] != _DEFAULTS[k] for k in CONFIG_KEYS)
                for key, value in _DEFAULTS.items():
                    globals()[key] = value
                path.unlink(missing_ok=True)
                _RUNTIME_CONFIG_STATE = (path.resolve(), None)
                if changed:
                    _RUNTIME_CONFIG_GENERATION += 1
                return dict(_DEFAULTS)

        changed = any(globals()[k] != _DEFAULTS[k] for k in CONFIG_KEYS)
        for key, value in _DEFAULTS.items():
            globals()[key] = value
        if changed:
            _RUNTIME_CONFIG_GENERATION += 1
        return dict(_DEFAULTS)


def get_chunker_version(
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> str:
    if chunk_size is None or chunk_overlap is None:
        reload_runtime_config_if_changed()
    cs = CHUNK_SIZE if chunk_size is None else int(chunk_size)
    co = CHUNK_OVERLAP if chunk_overlap is None else int(chunk_overlap)
    if cs == 800 and co == 100:
        return CHUNKER_VERSION
    return f"{CHUNKER_VERSION}:{cs}:{co}"


def save_runtime_config(config_path: Path | None = None) -> Path:
    """Persiste os overrides de runtime no arquivo JSON compartilhado entre serviços."""
    with _CONFIG_LOCK:
        path = RUNTIME_CONFIG_PATH if config_path is None else Path(config_path)
        with _runtime_config_lock(path):
            reload_runtime_config_if_changed(path)
            current = {key: globals()[key] for key in CONFIG_KEYS}
            _persist_runtime_overrides_locked(current, path)
            return path


def save_runtime_config_to_env(env_path: Path | None = None) -> Path:
    """Compatibilidade legada: persiste em runtime_config.json em vez de gravar .env no contêiner."""
    return save_runtime_config(config_path=env_path)


_STARTUP_VALIDATED = validate_and_normalize_config(
    {
        key: _DEFAULTS[key]
        for key in CONFIG_KEYS
        if key not in ("CHAT_MODEL", "EMBEDDING_MODEL") or _DEFAULTS[key]
    },
    base=_DEFAULTS,
)
for _key, _value in _STARTUP_VALIDATED.items():
    globals()[_key] = _value
    _DEFAULTS[_key] = _value

reload_runtime_config_if_changed()


def get_embeddings(model: str | None = None) -> NVIDIAEmbeddings:
    if model is None:
        reload_runtime_config_if_changed()
    resolved_model = (EMBEDDING_MODEL if model is None else model).strip()
    if not resolved_model:
        raise ValueError(
            "EMBEDDING_MODEL não configurado. Defina EMBEDDING_MODEL no arquivo .env."
        )
    return NVIDIAEmbeddings(
        model=resolved_model,
        api_key=os.getenv("NVIDIA_API_KEY"),
    )


class NvidiaRetrievalReranker:
    """Reranker via endpoint NVIDIA Retrieval (<RERANK_BASE_URL>/<modelo>/reranking).

    Mantém a interface usada pelo app (top_n, compress_documents) e grava o
    logit em metadata["relevance_score"].
    """

    BASE_URL = RERANK_BASE_URL

    def __init__(
        self,
        model: str,
        api_key: str,
        top_n: int | None = None,
        timeout: float = 30.0,
        base_url: str | None = None,
    ) -> None:
        resolved_base_url = (
            self.BASE_URL if base_url is None else base_url
        ).strip()
        if not resolved_base_url:
            raise ValueError(
                "RERANK_BASE_URL não configurado. Defina RERANK_BASE_URL no arquivo .env."
            )
        self.model = model
        self.api_key = api_key
        self.top_n = RERANK_TOP_N if top_n is None else int(top_n)
        self.timeout = timeout
        self.base_url = resolved_base_url

    @property
    def url(self) -> str:
        return f"{self.base_url.rstrip('/')}/{self.model}/reranking"

    def compress_documents(self, documents, query: str):
        if not documents:
            return []
        response = requests.post(
            self.url,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Accept": "application/json",
            },
            json={
                "model": self.model,
                "query": {"text": query},
                "passages": [{"text": d.page_content} for d in documents],
            },
            timeout=self.timeout,
        )
        response.raise_for_status()
        rankings = sorted(
            response.json()["rankings"], key=lambda r: r["logit"], reverse=True
        )
        result = []
        for r in rankings[: self.top_n]:
            doc = documents[r["index"]]
            result.append(
                doc.__class__(
                    page_content=doc.page_content,
                    metadata={**doc.metadata, "relevance_score": r["logit"]},
                )
            )
        return result


def get_reranker(
    model: str | None = None,
    top_n: int | None = None,
) -> NvidiaRetrievalReranker | None:
    if model is None or top_n is None:
        reload_runtime_config_if_changed()
    api_key = os.getenv("NVIDIA_API_KEY")
    rerank_model = (RERANK_MODEL if model is None else model).strip()
    if not api_key or not rerank_model:
        return None
    return NvidiaRetrievalReranker(
        model=rerank_model,
        api_key=api_key,
        top_n=RERANK_TOP_N if top_n is None else int(top_n),
    )


def get_llm(
    model: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
) -> ChatCloudflareWorkersAI:
    if model is None or temperature is None or max_tokens is None:
        reload_runtime_config_if_changed()
    resolved_model = (CHAT_MODEL if model is None else model).strip()
    if not resolved_model:
        raise ValueError(
            "CHAT_MODEL não configurado. Defina CHAT_MODEL no arquivo .env."
        )
    resolved_max_tokens = CHAT_MAX_TOKENS if max_tokens is None else int(max_tokens)
    return ChatCloudflareWorkersAI(
        model_name=resolved_model,
        temperature=CHAT_TEMPERATURE if temperature is None else float(temperature),
        max_tokens=resolved_max_tokens,
    )

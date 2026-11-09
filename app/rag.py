import json
import logging
import os
import shutil
import threading
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from filelock import FileLock
from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_cloudflare import ChatCloudflareWorkersAI

load_dotenv()
log = logging.getLogger(__name__)

INDEX_DIR = Path("faiss_index")
CACHE_DIR = Path("faiss_cache")
CACHE_LOCK_PATH = Path(".faiss_cache.lock")  # Mesma trava de ingest.py
EMBEDDING_MODEL = "nvidia/nemotron-3-embed-1b"

embeddings = NVIDIAEmbeddings(
    model=EMBEDDING_MODEL, api_key=os.getenv("NVIDIA_API_KEY")
)
llm = ChatCloudflareWorkersAI(
    model_name="@cf/meta/llama-3.1-8b-instruct", temperature=0.1
)

PROMPT = ChatPromptTemplate.from_template(
    """Responda à pergunta baseando-se APENAS no contexto fornecido abaixo.
Se a resposta não estiver no contexto, diga que não sabe.

Contexto:
{context}

Pergunta: {question}
"""
)
CHAIN = PROMPT | llm | StrOutputParser()


def has_index(folder: Path) -> bool:
    return (folder / "index.faiss").is_file() and (folder / "index.pkl").is_file()


def load_faiss(folder: Path) -> FAISS:
    if not has_index(folder):
        raise FileNotFoundError(f"Par de arquivos FAISS ausente: {folder}")
    store = FAISS.load_local(
        str(folder), embeddings, allow_dangerous_deserialization=True
    )
    mapping = store.index_to_docstore_id
    if (
        len(mapping) != store.index.ntotal
        or set(mapping) != set(range(store.index.ntotal))
        or len(set(mapping.values())) != len(mapping)
    ):
        raise ValueError(f"Índice FAISS inconsistente: {folder}")
    for doc_id in mapping.values():
        if not hasattr(store.docstore.search(doc_id), "metadata"):
            raise ValueError(f"Documento FAISS ausente: {doc_id}")
    return store


def read_pointer(path: Path) -> str | None:
    if not path.is_file():
        return None
    value = path.read_text(encoding="utf-8").strip()
    if not value or value in (".", "..") or Path(value).name != value:
        raise ValueError(f"Ponteiro de geração inválido: {path}")
    return value


class VersionedRetriever:
    """Lê CURRENT por requisição e mantém o snapshot carregado em memória."""

    def __init__(self, directory: Path = INDEX_DIR):
        self.directory = Path(directory)
        self.lock = threading.RLock()
        self.version: str | None = None
        self.vector_store: FAISS | None = None

    def _resolve(self) -> tuple[str | None, Path | None]:
        current = self.directory / "CURRENT"
        if current.exists():
            generation = read_pointer(current)
            if generation is None:
                raise ValueError("CURRENT sem geração")
            return generation, self.directory / "generations" / generation

        # Migração: aceita o layout antigo até ingest.py publicar CURRENT.
        if has_index(self.directory):
            return "legacy", self.directory
        if (self.directory / "index.faiss").exists() or (
            self.directory / "index.pkl"
        ).exists():
            raise RuntimeError("Índice legado incompleto; execute ingest.py")
        return None, None

    def _load_generation(self, version: str, folder: Path) -> FAISS | None:
        if version != "legacy":
            registry_file = folder / "registry.json"
            if not registry_file.is_file():
                raise RuntimeError(f"Registro ausente na geração {version}")
            registry = json.loads(registry_file.read_text(encoding="utf-8"))
            if not isinstance(registry, dict):
                raise ValueError("Registro inválido")
            if (folder / "empty.json").is_file():
                if has_index(folder) or any(
                    isinstance(item, dict) and item.get("num_chunks", 0) > 0
                    for item in registry.values()
                ):
                    raise ValueError("Snapshot vazio inconsistente")
                return None
        store = load_faiss(folder)
        if version != "legacy":
            expected = sum(item["num_chunks"] for item in registry.values())
            if store.index.ntotal != expected:
                raise ValueError(f"Contagem divergente na geração {version}")
        return store

    def snapshot(self) -> tuple[str | None, FAISS | None]:
        with self.lock:
            version, directory = self._resolve()
            if version == self.version:
                return self.version, self.vector_store
            if version is None:
                self.version, self.vector_store = None, None
                return None, None
            try:
                store = self._load_generation(version, directory)
            except Exception:
                # Falha de geração ativa é problema de integridade; não servir snapshot
                # desatualizado em silêncio. ingest.py é responsável pelo rollback.
                log.exception("Falha ao carregar geração RAG %s", version)
                raise
            self.version, self.vector_store = version, store
            log.info(
                "RAG: geração ativa %s (%s vetores)",
                version,
                0 if store is None else store.index.ntotal,
            )
            return version, store

    def current_version(self) -> str | None:
        return self._resolve()[0]


class RAGSemanticCache:
    """Cada entrada pertence a uma geração. Bloqueio também entre processos."""

    def __init__(
        self,
        embeddings,
        cache_dir="faiss_cache",
        distance_threshold=0.85,
        ttl_seconds=10,
        cleanup_interval=30,
    ):
        self.embeddings = embeddings
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.distance_threshold = distance_threshold
        self.ttl_seconds = ttl_seconds
        self.cleanup_interval = cleanup_interval
        self.last_cleanup = 0.0
        self.lock = threading.RLock()
        self.file_lock = FileLock(str(CACHE_LOCK_PATH), timeout=30)

    def _load(self) -> FAISS | None:
        if not has_index(self.cache_dir):
            if (self.cache_dir / "index.faiss").exists() or (
                self.cache_dir / "index.pkl"
            ).exists():
                raise RuntimeError("Cache FAISS incompleto")
            return None
        return load_faiss(self.cache_dir)

    def _save(self, store: FAISS) -> None:
        """A gravação usa staging, com lock para leitores/escritores cooperativos."""
        import uuid

        staging = self.cache_dir.with_name(
            f"{self.cache_dir.name}.tmp-{uuid.uuid4().hex}"
        )
        backup = self.cache_dir.with_name(
            f"{self.cache_dir.name}.bak-{uuid.uuid4().hex}"
        )
        try:
            store.save_local(str(staging))
            load_faiss(staging)
            self.cache_dir.rename(backup)
            try:
                staging.rename(self.cache_dir)
            except BaseException:
                backup.rename(self.cache_dir)
                raise
            shutil.rmtree(backup)
        finally:
            if staging.exists():
                shutil.rmtree(staging)

    def retrieve_cached_response(
        self, question: str, generation: str | None, debug: bool = False
    ) -> str | None:
        self.maybe_cleanup(debug)
        with self.lock, self.file_lock:
            store = self._load()
            if store is None or store.index.ntotal == 0:
                return None
            results = store.similarity_search_with_score(question, k=5)
            now = time.time()
            if debug:
                print(f"[CACHE] Vetores: {store.index.ntotal}; geração: {generation}")
            for doc, distance in results:
                metadata = doc.metadata
                valid = (
                    metadata.get("expires_at", 0) > now
                    and metadata.get("generation") == generation
                )
                if debug:
                    print(
                        {
                            "stored_question": doc.page_content,
                            "distance": float(distance),
                            "threshold": self.distance_threshold,
                            "valid_generation_and_ttl": valid,
                        }
                    )
                if valid and distance <= self.distance_threshold:
                    return metadata.get("response")
            return None

    def store_response(
        self,
        question: str,
        response: str,
        sources_ids: list[str],
        generation: str,
        source_files: list[str] | None = None,
    ) -> None:
        metadata = {
            "response": response,
            "expires_at": time.time() + self.ttl_seconds,
            "sources_ids": sources_ids,
            "source_files": source_files or [],
            "generation": generation,
        }
        # Embedding fora do bloqueio para reduzir contenção.
        vector = self.embeddings.embed_query(question)
        with self.lock, self.file_lock:
            store = (
                self._load()
            )  # Recarregar para não perder escritas de outros workers.
            if store is None:
                store = FAISS.from_embeddings(
                    text_embeddings=[(question, vector)],
                    embedding=self.embeddings,
                    metadatas=[metadata],
                )
            else:
                store.add_embeddings(
                    text_embeddings=[(question, vector)], metadatas=[metadata]
                )
            self._save(store)

    def cleanup_expired(self, debug: bool = False) -> int:
        with self.lock, self.file_lock:
            store = self._load()
            if store is None:
                return 0
            now = time.time()
            expired = []
            for doc_id in store.index_to_docstore_id.values():
                doc = store.docstore.search(doc_id)
                if doc.metadata.get("expires_at", 0) <= now:
                    expired.append(doc_id)
            if expired:
                store.delete(ids=expired)
                self._save(store)
                if debug:
                    print(f"[CACHE] Cleanup: {len(expired)} entradas removidas")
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


retriever_manager = VersionedRetriever()
semantic_cache = RAGSemanticCache(
    embeddings=embeddings,
    cache_dir=CACHE_DIR,
    distance_threshold=0.85,
    ttl_seconds=10,
)


def format_docs(docs) -> str:
    return "\n\n".join(doc.page_content for doc in docs)


def retrieve_with_diagnostics(question: str, k: int = 10):
    _, store = retriever_manager.snapshot()
    if store is None:
        return []
    return store.similarity_search_with_score(question, k=k)


def _source_info(documents) -> tuple[list[str], list[str]]:
    chunk_ids = []
    sources = []
    for doc in documents:
        source = doc.metadata.get("source_file") or doc.metadata.get("source")
        if isinstance(source, str):
            sources.append(source)
        chunk_id = doc.metadata.get("chunk_id") or getattr(doc, "id", None)
        if isinstance(chunk_id, str):
            chunk_ids.append(chunk_id)
    return list(dict.fromkeys(chunk_ids)), list(dict.fromkeys(sources))


def get_answer(question: str, debug: bool = False) -> str:
    # No máximo duas tentativas se a geração mudar durante a resposta.
    for attempt in range(2):
        generation, store = retriever_manager.snapshot()
        if generation is None or store is None or store.index.ntotal == 0:
            return "Não sei. Não há documentos indexados."

        cached = semantic_cache.retrieve_cached_response(
            question, generation=generation, debug=debug
        )
        if cached is not None:
            if retriever_manager.current_version() == generation:
                if debug:
                    print("CACHE HIT")
                return cached
            continue

        if debug:
            print("CACHE MISS")
        results = store.similarity_search_with_score(question, k=10)
        if debug:
            diagnostic = {
                "generation": generation,
                "query": question,
                "retrieved_docs": [doc.page_content[:200] for doc, _ in results],
                "retrieved_count": len(results),
                "distances": [round(float(score), 4) for _, score in results],
            }
            print(json.dumps(diagnostic, ensure_ascii=False))

        if not results:
            if retriever_manager.current_version() == generation:
                return "Não sei. Nenhum documento relevante foi encontrado."
            continue

        documents = [doc for doc, _ in results]
        response = CHAIN.invoke(
            {"context": format_docs(documents), "question": question}
        )
        if retriever_manager.current_version() != generation:
            log.warning(
                "Geração mudou durante resposta; nova tentativa (%s)", attempt + 1
            )
            continue
        ids, sources = _source_info(documents)
        semantic_cache.store_response(question, response, ids, generation, sources)
        if retriever_manager.current_version() == generation:
            return response
        log.warning("Geração mudou após gravação do cache; nova tentativa")
    raise RuntimeError(
        "O índice RAG foi atualizado durante a consulta; tente novamente"
    )

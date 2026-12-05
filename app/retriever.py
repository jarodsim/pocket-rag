from collections import Counter
import json
import logging
import math
from pathlib import Path
import re
import threading
import unicodedata

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings

import app.config as config
from app.config import INDEX_PATH, get_embeddings
from app.storage import has_index_files, load_faiss, read_pointer

log = logging.getLogger(__name__)

_PT_STOPWORDS = frozenset(
    {
        "a",
        "ao",
        "aos",
        "as",
        "com",
        "como",
        "da",
        "das",
        "de",
        "do",
        "dos",
        "e",
        "em",
        "esta",
        "este",
        "foi",
        "isso",
        "mais",
        "mas",
        "na",
        "nas",
        "no",
        "nos",
        "o",
        "os",
        "ou",
        "para",
        "pela",
        "pelo",
        "por",
        "qual",
        "quais",
        "que",
        "sao",
        "se",
        "sem",
        "ser",
        "sua",
        "suas",
        "seu",
        "seus",
        "um",
        "uma",
        "umas",
        "uns",
    }
)
_EN_STOPWORDS = frozenset(
    {
        "a",
        "about",
        "after",
        "all",
        "also",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "being",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "he",
        "her",
        "his",
        "how",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "more",
        "of",
        "on",
        "only",
        "or",
        "other",
        "our",
        "out",
        "over",
        "she",
        "should",
        "so",
        "some",
        "such",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "to",
        "too",
        "under",
        "up",
        "very",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
    }
)
_STOPWORD_SETS: dict[str, frozenset[str]] = {
    "pt": _PT_STOPWORDS,
    "en": _EN_STOPWORDS,
}
_TOKEN_RE = re.compile(r"[a-z0-9_]+")


def resolve_stopwords(
    mode: str | None = None,
    language: str | None = None,
) -> frozenset[str]:
    """Resolve the active BM25 stopword set from BM25_STOPWORDS and RAG_LANGUAGE."""
    if mode is None or language is None:
        config.reload_runtime_config_if_changed()
    effective_mode = config.normalize_bm25_stopwords(
        config.BM25_STOPWORDS if mode is None else mode
    )
    effective_lang = config.normalize_rag_language(
        config.RAG_LANGUAGE if language is None else language
    )
    if effective_mode == "none":
        return frozenset()
    if effective_mode == "auto":
        if effective_lang == "auto":
            return _PT_STOPWORDS | _EN_STOPWORDS
        return _STOPWORD_SETS.get(effective_lang, _PT_STOPWORDS)
    combined: set[str] = set()
    for part in effective_mode.split(","):
        combined.update(_STOPWORD_SETS.get(part, ()))
    return frozenset(combined)


def tokenize(
    text: str,
    stopwords: frozenset[str] | None = None,
) -> list[str]:
    normalized = "".join(
        ch
        for ch in unicodedata.normalize("NFKD", text.lower())
        if not unicodedata.combining(ch)
    )
    raw_tokens = _TOKEN_RE.findall(normalized)
    expanded: list[str] = []
    for token in raw_tokens:
        if len(token) > 1 or token.isdigit():
            expanded.append(token)
        if "_" in token:
            for part in token.split("_"):
                if len(part) > 1 or part.isdigit():
                    expanded.append(part)
    active_stopwords = resolve_stopwords() if stopwords is None else stopwords
    if not active_stopwords:
        return expanded
    filtered = [t for t in expanded if t not in active_stopwords]
    return filtered if filtered else expanded


def tokenize_pt(text: str) -> list[str]:
    return tokenize(text, stopwords=_PT_STOPWORDS)


def _doc_key(doc: Document) -> str:
    chunk_id = doc.metadata.get("chunk_id") or getattr(doc, "id", None)
    if isinstance(chunk_id, str) and chunk_id:
        return chunk_id
    src = doc.metadata.get("source_file") or doc.metadata.get("source") or ""
    return f"{src}::{hash(doc.page_content)}"


class BM25Index:
    """Índice Okapi BM25 leve em memória, sincronizado com o snapshot FAISS."""

    def __init__(
        self,
        documents: list[Document],
        k1: float = 1.5,
        b: float = 0.75,
        stopwords: frozenset[str] | None = None,
    ):
        self.documents = documents
        self.k1 = k1
        self.b = b
        self.stopwords = resolve_stopwords() if stopwords is None else stopwords
        self.doc_Count = len(documents)
        self.doc_freqs: list[Counter[str]] = []
        self.doc_lens: list[int] = []
        df: Counter[str] = Counter()

        for doc in documents:
            tokens = tokenize(doc.page_content, stopwords=self.stopwords)
            counts = Counter(tokens)
            self.doc_freqs.append(counts)
            self.doc_lens.append(len(tokens))
            for term in counts:
                df[term] += 1

        self.avgdl = (
            sum(self.doc_lens) / self.doc_Count if self.doc_Count > 0 else 1.0
        ) or 1.0
        self.idf: dict[str, float] = {
            term: math.log(1.0 + (self.doc_Count - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def search(self, query: str, k: int | None = None) -> list[tuple[Document, float]]:
        effective_k = config.HYBRID_SEARCH_K if k is None else k
        if not self.documents or effective_k <= 0:
            return []
        query_terms = tokenize(query, stopwords=self.stopwords)
        if not query_terms:
            return []
        scored: list[tuple[int, float]] = []
        for idx, counts in enumerate(self.doc_freqs):
            dl = self.doc_lens[idx]
            norm = self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
            score = 0.0
            for term in query_terms:
                tf = counts.get(term, 0)
                if tf <= 0:
                    continue
                idf = self.idf.get(term, 0.0)
                score += idf * ((tf * (self.k1 + 1.0)) / (tf + norm))
            if score > 0.0:
                scored.append((idx, score))
        scored.sort(key=lambda item: item[1], reverse=True)
        return [(self.documents[idx], score) for idx, score in scored[:effective_k]]


class VersionedRetriever:
    """Lê CURRENT por requisição e mantém o snapshot e o índice BM25 em memória."""

    def __init__(
        self,
        directory: Path = INDEX_PATH,
        embeddings: NVIDIAEmbeddings | None = None,
    ):
        self.directory = Path(directory)
        self.embeddings = embeddings or get_embeddings()
        self.lock = threading.RLock()
        self.version: str | None = None
        self.vector_store: FAISS | None = None
        self.bm25_index: BM25Index | None = None
        self._bm25_stopwords: frozenset[str] | None = None

    def _resolve(self) -> tuple[str | None, Path | None]:
        current = self.directory / "CURRENT"
        if current.exists():
            generation = read_pointer(current)
            if generation is None:
                raise ValueError("CURRENT sem geração")
            return generation, self.directory / "generations" / generation

        # Migração: aceita o layout antigo até ingest.py publicar CURRENT.
        if has_index_files(self.directory):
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
                if has_index_files(folder) or any(
                    isinstance(item, dict) and item.get("num_chunks", 0) > 0
                    for item in registry.values()
                ):
                    raise ValueError("Snapshot vazio inconsistente")
                return None
        store = load_faiss(folder, self.embeddings)
        if version != "legacy":
            expected = sum(item["num_chunks"] for item in registry.values())
            if store.index.ntotal != expected:
                raise ValueError(f"Contagem divergente na geração {version}")
        return store

    @staticmethod
    def _build_bm25(
        store: FAISS | None,
        stopwords: frozenset[str] | None = None,
    ) -> BM25Index | None:
        if store is None or store.index.ntotal == 0:
            return None
        docs: list[Document] = []
        for doc_id in store.index_to_docstore_id.values():
            doc = store.docstore.search(doc_id)
            if isinstance(doc, Document):
                docs.append(doc)
        return BM25Index(docs, stopwords=stopwords) if docs else None

    def snapshot_with_bm25(
        self,
    ) -> tuple[str | None, FAISS | None, BM25Index | None]:
        with self.lock:
            stopwords = resolve_stopwords()
            version, directory = self._resolve()
            if version == self.version:
                if self.vector_store is not None and stopwords != self._bm25_stopwords:
                    self.bm25_index = self._build_bm25(
                        self.vector_store, stopwords=stopwords
                    )
                    self._bm25_stopwords = stopwords
                return self.version, self.vector_store, self.bm25_index
            if version is None:
                self.version, self.vector_store, self.bm25_index = None, None, None
                self._bm25_stopwords = None
                return None, None, None
            try:
                store = self._load_generation(version, directory)
                bm25 = self._build_bm25(store, stopwords=stopwords)
            except Exception:
                # Falha de geração ativa é problema de integridade; não servir snapshot
                # desatualizado em silêncio. ingest.py é responsável pelo rollback.
                log.exception("Falha ao carregar geração RAG %s", version)
                raise
            self.version = version
            self.vector_store = store
            self.bm25_index = bm25
            self._bm25_stopwords = stopwords
            log.info(
                "RAG: geração ativa %s (%s vetores)",
                version,
                0 if store is None else store.index.ntotal,
            )
            return version, store, bm25

    def snapshot(self) -> tuple[str | None, FAISS | None]:
        version, store, _ = self.snapshot_with_bm25()
        return version, store

    def hybrid_search(
        self,
        question: str,
        query_embedding: list[float] | None = None,
        k: int | None = None,
        rrf_k: int | None = None,
        store: FAISS | None = None,
        bm25: BM25Index | None = None,
    ) -> list[tuple[Document, float]]:
        """Combina busca vetorial (FAISS) e lexical (BM25) via Reciprocal Rank Fusion."""
        effective_k = config.HYBRID_SEARCH_K if k is None else k
        effective_rrf_k = config.RRF_K if rrf_k is None else rrf_k
        if store is None:
            _, store, bm25 = self.snapshot_with_bm25()
        elif bm25 is None:
            bm25 = self._build_bm25(store)
        if store is None or store.index.ntotal == 0:
            return []

        if query_embedding is not None:
            vec_results = store.similarity_search_with_score_by_vector(
                query_embedding, k=effective_k
            )
        else:
            vec_results = store.similarity_search_with_score(question, k=effective_k)

        bm25_results = bm25.search(question, k=effective_k) if bm25 is not None else []

        docs_by_key: dict[str, Document] = {}
        rrf_scores: dict[str, float] = {}
        vec_distances: dict[str, float] = {}
        bm25_scores: dict[str, float] = {}

        for rank, (doc, distance) in enumerate(vec_results):
            key = _doc_key(doc)
            docs_by_key[key] = doc
            vec_distances[key] = float(distance)
            rrf_scores[key] = rrf_scores.get(key, 0.0) + 1.0 / (effective_rrf_k + rank + 1)

        for rank, (doc, score) in enumerate(bm25_results):
            key = _doc_key(doc)
            docs_by_key.setdefault(key, doc)
            bm25_scores[key] = float(score)
            rrf_scores[key] = rrf_scores.get(key, 0.0) + 1.0 / (effective_rrf_k + rank + 1)

        ranked_keys = sorted(
            rrf_scores,
            key=lambda key: (
                -rrf_scores[key],
                vec_distances.get(key, float("inf")),
            ),
        )[:effective_k]

        fused: list[tuple[Document, float]] = []
        for key in ranked_keys:
            base_doc = docs_by_key[key]
            rrf_score = rrf_scores[key]
            meta = {
                **base_doc.metadata,
                "rrf_score": round(rrf_score, 6),
                "vector_distance": (
                    round(vec_distances[key], 4) if key in vec_distances else None
                ),
                "bm25_score": (
                    round(bm25_scores[key], 4) if key in bm25_scores else None
                ),
            }
            fused.append((base_doc.model_copy(update={"metadata": meta}), rrf_score))
        return fused

    def current_version(self) -> str | None:
        return self._resolve()[0]

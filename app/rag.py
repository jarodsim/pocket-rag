import json
import logging
import threading
import time
from typing import Any
import warnings

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from app.cache import RAGSemanticCache
import app.config as config
from app.config import (
    CACHE_DISTANCE_THRESHOLD,
    CACHE_PATH,
    CACHE_TTL_SECONDS,
    INDEX_PATH,
    RERANK_SCORE_THRESHOLD,
    RERANK_TOP_N,
    get_embeddings,
    get_llm,
    get_reranker,
    get_runtime_config,
    validate_and_normalize_config,
)
from app.metrics import hash_text, record, timed
from app.retriever import VersionedRetriever

log = logging.getLogger(__name__)

_RUNTIME_LOCK = threading.RLock()

embeddings = get_embeddings()
llm = get_llm()
reranker = get_reranker()
_active_embedding_model = config.EMBEDDING_MODEL
_active_chat_model = config.CHAT_MODEL
_active_chat_temperature = config.CHAT_TEMPERATURE
_active_chat_max_tokens = config.CHAT_MAX_TOKENS
_active_rerank_model = config.RERANK_MODEL
_active_rag_language = config.RAG_LANGUAGE
_active_prompt_template = config.RAG_PROMPT_TEMPLATE
_synced_config_generation = config.get_runtime_config_generation()

PROMPT_TEMPLATES: dict[str, str] = {
    "pt": """Responda à pergunta baseando-se APENAS no contexto fornecido abaixo.
Se a resposta não estiver no contexto, diga que não sabe.
Não mencione nem cite arquivos, seções ou fontes na resposta; as fontes são exibidas separadamente pela interface.

Contexto:
{context}

Pergunta: {question}
""",
    "en": """Answer the question based ONLY on the context provided below.
If the answer is not in the context, say that you do not know.
Do not mention or cite file names, sections, or sources in your answer; sources are displayed separately by the interface.

Context:
{context}

Question: {question}
""",
    "auto": """Answer the question in the same language as the user's question, based ONLY on the context provided below.
If the answer is not in the context, clearly state that you do not know (in the same language as the question).
Do not mention or cite file names, sections, or sources in your answer; sources are displayed separately by the interface.

Context:
{context}

Question: {question}
""",
}

_FALLBACK_MESSAGES: dict[str, dict[str, str]] = {
    "pt": {
        "no_index": "Não sei. Não há documentos indexados.",
        "no_results": "Não sei. Nenhum documento relevante foi encontrado.",
    },
    "en": {
        "no_index": "I don't know. There are no indexed documents.",
        "no_results": "I don't know. No relevant documents were found.",
    },
    "auto": {
        "no_index": "I don't know. There are no indexed documents.",
        "no_results": "I don't know. No relevant documents were found.",
    },
}


def build_prompt_template(
    language: str | None = None,
    custom_template: str | None = None,
) -> ChatPromptTemplate:
    template = (
        config.RAG_PROMPT_TEMPLATE if custom_template is None else custom_template
    ).strip()
    if not template:
        lang = config.normalize_rag_language(
            config.RAG_LANGUAGE if language is None else language
        )
        template = PROMPT_TEMPLATES[lang]
    return ChatPromptTemplate.from_template(template)


def _fallback_message(key: str, language: str | None = None) -> str:
    lang = config.normalize_rag_language(
        config.RAG_LANGUAGE if language is None else language
    )
    return _FALLBACK_MESSAGES.get(lang, _FALLBACK_MESSAGES["en"])[key]


PROMPT = build_prompt_template(_active_rag_language, _active_prompt_template)
CHAIN = PROMPT | llm | StrOutputParser()

retriever_manager = VersionedRetriever(directory=INDEX_PATH, embeddings=embeddings)
semantic_cache = RAGSemanticCache(
    embeddings=embeddings,
    cache_dir=CACHE_PATH,
    distance_threshold=CACHE_DISTANCE_THRESHOLD,
    ttl_seconds=CACHE_TTL_SECONDS,
)

record("config", **get_runtime_config())


def sync_runtime_components() -> dict[str, Any]:
    """Sincroniza instâncias em memória (cache, reranker, LLM, embeddings) com app.config."""
    global CACHE_DISTANCE_THRESHOLD, CACHE_TTL_SECONDS, RERANK_TOP_N, RERANK_SCORE_THRESHOLD
    global embeddings, llm, reranker, PROMPT, CHAIN
    global _active_embedding_model, _active_chat_model, _active_chat_temperature, _active_chat_max_tokens, _active_rerank_model
    global _active_rag_language, _active_prompt_template
    global _synced_config_generation

    with _RUNTIME_LOCK:
        cfg = get_runtime_config()
        gen = config.get_runtime_config_generation()
        CACHE_DISTANCE_THRESHOLD = cfg["CACHE_DISTANCE_THRESHOLD"]
        CACHE_TTL_SECONDS = cfg["CACHE_TTL_SECONDS"]
        RERANK_TOP_N = cfg["RERANK_TOP_N"]
        RERANK_SCORE_THRESHOLD = cfg["RERANK_SCORE_THRESHOLD"]

        semantic_cache.distance_threshold = cfg["CACHE_DISTANCE_THRESHOLD"]
        semantic_cache.ttl_seconds = cfg["CACHE_TTL_SECONDS"]
        semantic_cache.cleanup_interval = cfg["CACHE_CLEANUP_INTERVAL"]
        semantic_cache.flush_batch_size = max(1, int(cfg["CACHE_FLUSH_BATCH_SIZE"]))
        semantic_cache.flush_interval = max(0.0, float(cfg["CACHE_FLUSH_INTERVAL"]))

        if cfg["EMBEDDING_MODEL"] != _active_embedding_model:
            embeddings = get_embeddings(model=cfg["EMBEDDING_MODEL"])
            retriever_manager.embeddings = embeddings
            semantic_cache.embeddings = embeddings
            _active_embedding_model = cfg["EMBEDDING_MODEL"]

        prompt_changed = (
            cfg["RAG_LANGUAGE"] != _active_rag_language
            or cfg["RAG_PROMPT_TEMPLATE"] != _active_prompt_template
        )
        if prompt_changed:
            PROMPT = build_prompt_template(
                cfg["RAG_LANGUAGE"],
                cfg["RAG_PROMPT_TEMPLATE"],
            )
            _active_rag_language = cfg["RAG_LANGUAGE"]
            _active_prompt_template = cfg["RAG_PROMPT_TEMPLATE"]

        llm_changed = (
            cfg["CHAT_MODEL"] != _active_chat_model
            or cfg["CHAT_TEMPERATURE"] != _active_chat_temperature
            or cfg["CHAT_MAX_TOKENS"] != _active_chat_max_tokens
        )
        if llm_changed:
            llm = get_llm(
                model=cfg["CHAT_MODEL"],
                temperature=cfg["CHAT_TEMPERATURE"],
                max_tokens=cfg["CHAT_MAX_TOKENS"],
            )
            _active_chat_model = cfg["CHAT_MODEL"]
            _active_chat_temperature = cfg["CHAT_TEMPERATURE"]
            _active_chat_max_tokens = cfg["CHAT_MAX_TOKENS"]

        if prompt_changed or llm_changed:
            CHAIN = PROMPT | llm | StrOutputParser()

        if cfg["RERANK_MODEL"] != _active_rerank_model:
            reranker = get_reranker(
                model=cfg["RERANK_MODEL"],
                top_n=cfg["RERANK_TOP_N"],
            )
            _active_rerank_model = cfg["RERANK_MODEL"]
        elif reranker is not None:
            reranker.top_n = cfg["RERANK_TOP_N"]

        _synced_config_generation = gen
        record("config", **cfg)
        return cfg


def sync_runtime_components_if_changed() -> dict[str, Any]:
    """Recarrega runtime_config.json se alterado externamente e sincroniza os componentes."""
    config.reload_runtime_config_if_changed()
    if _synced_config_generation != config.get_runtime_config_generation():
        return sync_runtime_components()
    return get_runtime_config()


def format_docs(docs, language: str | None = None) -> str:
    # Mitiga lost-in-the-middle: posiciona os mais relevantes nas extremidades
    # (início e fim) e os menos relevantes no centro -> [1º, 3º, 5º, ..., 4º, 2º]
    ordered = docs[::2] + docs[1::2][::-1]
    lang = config.normalize_rag_language(
        config.RAG_LANGUAGE if language is None else language
    )
    src_label = "Fonte" if lang == "pt" else "Source"
    sec_label = "Seção" if lang == "pt" else "Section"

    formatted = []
    for doc in ordered:
        source = doc.metadata.get("source_file") or doc.metadata.get("source")
        section = doc.metadata.get("section")
        if source and section:
            header = f"[{src_label}: {source} | {sec_label}: {section}]"
        elif source:
            header = f"[{src_label}: {source}]"
        else:
            header = ""
        content = doc.page_content.strip()
        formatted.append(f"{header}\n{content}" if header else content)
    return "\n\n---\n\n".join(formatted)


def rerank_documents(
    question: str,
    documents: list,
    top_n: int | None = None,
    score_threshold: float | None = None,
    rerank_model: str | None = None,
) -> list:
    if not documents:
        return []
    sync_runtime_components_if_changed()
    effective_top_n = config.RERANK_TOP_N if top_n is None else int(top_n)
    effective_threshold = (
        config.RERANK_SCORE_THRESHOLD
        if score_threshold is None
        else float(score_threshold)
    )
    active_reranker = reranker
    if rerank_model is not None and rerank_model != _active_rerank_model:
        active_reranker = get_reranker(model=rerank_model, top_n=len(documents))
    if active_reranker is None:
        return documents[:effective_top_n]
    try:
        active_reranker.top_n = max(effective_top_n, len(documents))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ranked = list(
                active_reranker.compress_documents(
                    documents=documents, query=question
                )
            )
        if not ranked:
            return documents[:effective_top_n]
        filtered = [
            doc
            for doc in ranked[:effective_top_n]
            if float(doc.metadata.get("relevance_score", 0.0)) >= effective_threshold
        ]
        return filtered if filtered else [ranked[0]]
    except Exception:
        log.warning(
            "Falha no reranker; usando ordenação híbrida (RRF)", exc_info=True
        )
        return documents[:effective_top_n]


def retrieve_with_diagnostics(
    question: str,
    k: int | None = None,
    query_embedding: list[float] | None = None,
):
    effective_k = config.HYBRID_SEARCH_K if k is None else k
    return retriever_manager.hybrid_search(
        question, query_embedding=query_embedding, k=effective_k
    )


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


def _serialize_chunk_diagnostics(documents: list) -> list[dict[str, Any]]:
    chunks = []
    for idx, doc in enumerate(documents, start=1):
        meta = doc.metadata or {}
        rel = meta.get("relevance_score")
        rrf = meta.get("rrf_score")
        vdist = meta.get("vector_distance")
        bm25 = meta.get("bm25_score")
        chunks.append(
            {
                "rank": idx,
                "chunk_id": meta.get("chunk_id") or getattr(doc, "id", None),
                "source": meta.get("source_file") or meta.get("source"),
                "section": meta.get("section"),
                "relevance_score": round(float(rel), 4) if rel is not None else None,
                "rrf_score": round(float(rrf), 6) if rrf is not None else None,
                "vector_distance": round(float(vdist), 4) if vdist is not None else None,
                "bm25_score": round(float(bm25), 4) if bm25 is not None else None,
                "preview": doc.page_content[:240],
            }
        )
    return chunks


def answer_with_sources(
    question: str,
    debug: bool = False,
    config_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Responde à pergunta e registra métricas (apenas hash do texto, nunca o texto)."""
    started = time.perf_counter()
    base_meta = {
        "q_hash": hash_text(question),
        "q_len": len(question),
        "overrides": bool(config_overrides),
    }
    try:
        result = _answer_with_sources(question, debug, config_overrides)
    except BaseException as exc:
        record(
            "query",
            (time.perf_counter() - started) * 1000,
            ok=False,
            error=type(exc).__name__,
            **base_meta,
        )
        raise
    diag = result.get("diagnostics") or {}
    cache_info = diag.get("cache") or {}
    if result.get("cached"):
        outcome = "hit"
    elif not cache_info.get("enabled", True):
        outcome = "bypass"
    elif not diag.get("hybrid_count"):
        outcome = "empty"
    else:
        outcome = "miss"
    record(
        "query",
        (time.perf_counter() - started) * 1000,
        outcome=outcome,
        answer_len=len(result.get("answer") or ""),
        sources=len(result.get("sources") or []),
        generation=diag.get("generation"),
        nearest_distance=cache_info.get("nearest_distance"),
        hybrid_count=diag.get("hybrid_count"),
        reranked_count=diag.get("reranked_count"),
        **base_meta,
    )
    return result


def _answer_with_sources(
    question: str,
    debug: bool = False,
    config_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    start_time = time.perf_counter()
    current_cfg = sync_runtime_components_if_changed()
    effective_cfg = (
        validate_and_normalize_config(config_overrides, base=current_cfg)
        if config_overrides
        else current_cfg
    )
    cache_enabled = bool(effective_cfg["CACHE_ENABLED"])
    cache_threshold = float(effective_cfg["CACHE_DISTANCE_THRESHOLD"])
    cache_ttl = int(effective_cfg["CACHE_TTL_SECONDS"])
    rerank_top_n = int(effective_cfg["RERANK_TOP_N"])
    rerank_score_threshold = float(effective_cfg["RERANK_SCORE_THRESHOLD"])
    rerank_model = str(effective_cfg["RERANK_MODEL"])
    hybrid_k = max(int(effective_cfg["HYBRID_SEARCH_K"]), rerank_top_n)
    rrf_k = int(effective_cfg["RRF_K"])
    chat_model = str(effective_cfg["CHAT_MODEL"])
    chat_temperature = float(effective_cfg["CHAT_TEMPERATURE"])
    chat_max_tokens = int(effective_cfg["CHAT_MAX_TOKENS"])
    rag_language = str(effective_cfg["RAG_LANGUAGE"])
    prompt_template = str(effective_cfg["RAG_PROMPT_TEMPLATE"])

    # No máximo duas tentativas se a geração mudar durante a resposta.
    query_embedding: list[float] | None = None
    for attempt in range(2):
        generation, store, bm25 = retriever_manager.snapshot_with_bm25()
        if generation is None or store is None or store.index.ntotal == 0:
            return {
                "answer": _fallback_message("no_index", rag_language),
                "sources": [],
                "cached": False,
                "diagnostics": {
                    "latency_ms": round((time.perf_counter() - start_time) * 1000, 1),
                    "generation": generation,
                    "cache": {"enabled": cache_enabled, "hit": False},
                    "hybrid_count": 0,
                    "reranked_count": 0,
                    "chunks": [],
                    "config": effective_cfg,
                },
            }

        if query_embedding is None:
            with timed("embed.query"):
                query_embedding = embeddings.embed_query(question)

        cache_diag: dict[str, Any] = {
            "enabled": cache_enabled,
            "hit": False,
            "threshold": cache_threshold,
            "nearest_distance": None,
            "nearest_question": None,
        }
        if cache_enabled:
            with timed("cache.lookup") as lookup_meta:
                cached = semantic_cache.retrieve_cached_entry(
                    question,
                    generation=generation,
                    debug=debug,
                    query_embedding=query_embedding,
                    distance_threshold=cache_threshold,
                    diagnostics_out=cache_diag,
                    language=rag_language,
                )
                lookup_meta["hit"] = cached is not None
                lookup_meta["entries"] = cache_diag.get("entries")
                lookup_meta["nearest_distance"] = cache_diag.get("nearest_distance")
            if cached is not None and cached.get("response") is not None:
                if retriever_manager.current_version() == generation:
                    if debug:
                        print("CACHE HIT")
                    cache_diag["hit"] = True
                    return {
                        "answer": cached["response"],
                        "sources": cached.get("sources", []),
                        "cached": True,
                        "diagnostics": {
                            "latency_ms": round(
                                (time.perf_counter() - start_time) * 1000, 1
                            ),
                            "generation": generation,
                            "cache": cache_diag,
                            "hybrid_count": 0,
                            "reranked_count": 0,
                            "chunks": [],
                            "config": effective_cfg,
                        },
                    }
                continue

        if debug:
            print("CACHE MISS")
        with timed("retrieval.hybrid", k=hybrid_k) as retrieval_meta:
            results = retriever_manager.hybrid_search(
                question,
                query_embedding=query_embedding,
                k=hybrid_k,
                rrf_k=rrf_k,
                store=store,
                bm25=bm25,
            )
            retrieval_meta["results"] = len(results)
        if not results:
            if retriever_manager.current_version() == generation:
                return {
                    "answer": _fallback_message("no_results", rag_language),
                    "sources": [],
                    "cached": False,
                    "diagnostics": {
                        "latency_ms": round(
                            (time.perf_counter() - start_time) * 1000, 1
                        ),
                        "generation": generation,
                        "cache": cache_diag,
                        "hybrid_count": 0,
                        "reranked_count": 0,
                        "chunks": [],
                        "config": effective_cfg,
                    },
                }
            continue

        candidate_docs = [doc for doc, _ in results]
        with timed("rerank", candidates=len(candidate_docs)) as rerank_meta:
            documents = rerank_documents(
                question,
                candidate_docs,
                top_n=rerank_top_n,
                score_threshold=rerank_score_threshold,
                rerank_model=rerank_model,
            )
            rerank_meta["kept"] = len(documents)
        if debug:
            diagnostic = {
                "generation": generation,
                "query": question,
                "hybrid_count": len(results),
                "reranked_count": len(documents),
                "retrieved_docs": [doc.page_content[:200] for doc in documents],
                "rrf_scores": [round(float(score), 6) for _, score in results],
                "relevance_scores": [
                    round(float(doc.metadata["relevance_score"]), 4)
                    for doc in documents
                    if "relevance_score" in doc.metadata
                ],
            }
            print(json.dumps(diagnostic, ensure_ascii=False))

        active_chain = CHAIN
        needs_custom_prompt = (
            rag_language != _active_rag_language
            or prompt_template != _active_prompt_template
        )
        needs_custom_llm = (
            chat_model != _active_chat_model
            or chat_temperature != _active_chat_temperature
            or chat_max_tokens != _active_chat_max_tokens
        )
        if needs_custom_prompt or needs_custom_llm:
            active_prompt = (
                build_prompt_template(rag_language, prompt_template)
                if needs_custom_prompt
                else PROMPT
            )
            active_llm = (
                get_llm(
                    model=chat_model,
                    temperature=chat_temperature,
                    max_tokens=chat_max_tokens,
                )
                if needs_custom_llm
                else llm
            )
            active_chain = active_prompt | active_llm | StrOutputParser()

        context = format_docs(documents, language=rag_language)
        with timed(
            "llm",
            model=chat_model,
            max_tokens=chat_max_tokens,
            context_chars=len(context),
        ) as llm_meta:
            response = active_chain.invoke({"context": context, "question": question})
            llm_meta["answer_chars"] = len(response)
        if retriever_manager.current_version() != generation:
            log.warning(
                "Geração mudou durante resposta; nova tentativa (%s)", attempt + 1
            )
            continue
        ids, sources = _source_info(documents)
        if cache_enabled:
            with timed("cache.store") as store_meta:
                semantic_cache.store_response(
                    question,
                    response,
                    ids,
                    generation,
                    sources,
                    query_embedding=query_embedding,
                    ttl_seconds=cache_ttl,
                    language=rag_language,
                )
                store_meta["entries"] = semantic_cache.entry_count()
        if retriever_manager.current_version() == generation:
            return {
                "answer": response,
                "sources": sources,
                "cached": False,
                "diagnostics": {
                    "latency_ms": round(
                        (time.perf_counter() - start_time) * 1000, 1
                    ),
                    "generation": generation,
                    "cache": cache_diag,
                    "hybrid_count": len(results),
                    "reranked_count": len(documents),
                    "chunks": _serialize_chunk_diagnostics(documents),
                    "config": effective_cfg,
                },
            }
        log.warning("Geração mudou após gravação do cache; nova tentativa")
    raise RuntimeError(
        "O índice RAG foi atualizado durante a consulta; tente novamente"
    )


def get_answer(question: str, debug: bool = False) -> str:
    return answer_with_sources(question, debug=debug)["answer"]

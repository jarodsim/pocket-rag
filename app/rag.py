import os
import json
import time
from pathlib import Path
from dotenv import load_dotenv
import threading
from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_cloudflare import ChatCloudflareWorkersAI

load_dotenv()


class RAGSemanticCache:
    def __init__(
        self,
        embeddings,
        cache_dir="faiss_cache",
        distance_threshold=0.85,
        ttl_seconds=10,
    ):
        self.embeddings = embeddings
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.distance_threshold = distance_threshold
        self.ttl_seconds = ttl_seconds
        self.lock = threading.RLock()

        self.vector_store = None

        if (self.cache_dir / "index.faiss").exists():
            self.vector_store = FAISS.load_local(
                str(self.cache_dir),
                embeddings,
                allow_dangerous_deserialization=True,
            )

        self.cleanup_interval = 30
        self.cleanup_expired()
        self.last_cleanup = time.monotonic()

    def retrieve_cached_response(self, question, debug: bool = False):
        self.maybe_cleanup(debug=debug)

        if self.vector_store is None:
            if debug:
                print("[CACHE] Índice não inicializado")
            return None

        if debug:
            print(f"[CACHE] Total de vetores: {self.vector_store.index.ntotal}")
            print(f"[CACHE] Pergunta: {question!r}")

        now = time.time()

        results = self.vector_store.similarity_search_with_score(
            question,
            k=5,
        )

        if not results:
            if debug:
                print("[CACHE] Nenhum vetor encontrado")
            return None

        for doc, distance in results:
            expires_at = doc.metadata.get("expires_at", 0)
            valid = expires_at > now

            if debug:
                print(
                    {
                        "stored_question": doc.page_content,
                        "distance": float(distance),
                        "threshold": self.distance_threshold,
                        "ttl_valid": valid,
                        "seconds_remaining": round(expires_at - now, 2),
                    }
                )

            if valid and distance <= self.distance_threshold:
                if debug:
                    print("[CACHE] HIT")
                return doc.metadata["response"]

        if debug:
            print("[CACHE] MISS: nenhuma entrada aprovada")
        return None

    def store_response(self, question, response):
        with self.lock:
            metadata = {
                "response": response,
                "expires_at": time.time() + self.ttl_seconds,
            }

            question_embedding = self.embeddings.embed_query(question)

            if self.vector_store is None:
                self.vector_store = FAISS.from_embeddings(
                    text_embeddings=[(question, question_embedding)],
                    embedding=self.embeddings,
                    metadatas=[metadata],
                )
            else:
                self.vector_store.add_embeddings(
                    text_embeddings=[(question, question_embedding)],
                    metadatas=[metadata],
                )

            self.vector_store.save_local(str(self.cache_dir))

    def cleanup_expired(self, debug: bool = False) -> int:
        """Remove entradas expiradas do cache FAISS."""
        with self.lock:
            if self.vector_store is None:
                return 0

            now = time.time()
            expired_ids = []

            for doc_id in list(self.vector_store.index_to_docstore_id.values()):
                doc = self.vector_store.docstore.search(doc_id)

                if not hasattr(doc, "metadata"):
                    raise RuntimeError(f"Documento não encontrado no cache: {doc_id}")

                expires_at = doc.metadata.get("expires_at", 0)

                if expires_at <= now:
                    expired_ids.append(doc_id)

            if not expired_ids:
                return 0

            self.vector_store.delete(ids=expired_ids)
            self.vector_store.save_local(str(self.cache_dir))

            if debug:
                print(
                    f"[CACHE] Cleanup: {len(expired_ids)} "
                    "entradas expiradas removidas"
                )

            return len(expired_ids)

    def maybe_cleanup(self, debug: bool = False):
        """Executa limpeza no máximo uma vez por intervalo."""
        now = time.monotonic()

        if now - self.last_cleanup < self.cleanup_interval:
            return

        self.cleanup_expired(debug=debug)
        self.last_cleanup = now


embeddings = NVIDIAEmbeddings(
    model="nvidia/nemotron-3-embed-1b", api_key=os.getenv("NVIDIA_API_KEY")
)

vectorstore = FAISS.load_local(
    "faiss_index", embeddings, allow_dangerous_deserialization=True
)

llm = ChatCloudflareWorkersAI(
    model_name="@cf/meta/llama-3.1-8b-instruct", temperature=0.1
)

semantic_cache = RAGSemanticCache(
    embeddings=embeddings,
    cache_dir="faiss_cache",
    distance_threshold=0.85,
    ttl_seconds=10,
)

template = """Responda à pergunta baseando-se APENAS no contexto fornecido abaixo.
Se a resposta não estiver no contexto, diga que não sabe.

Contexto:
{context}

Pergunta: {question}
"""
prompt = ChatPromptTemplate.from_template(template)


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)


def get_answer(question: str, debug: bool = False):
    cached_response = semantic_cache.retrieve_cached_response(question, debug=debug)

    if cached_response is not None:
        if debug:
            print("CACHE HIT")
        return cached_response

    if debug:
        print("CACHE MISS")

    results = retrieve_with_diagnostics(question, k=10)

    if debug:
        diagnostic = {
            "query": question,
            "retrieved_docs": [doc.page_content[:200] for doc, _ in results],
            "retrieved_count": len(results),
            "distances": [round(float(score), 4) for _, score in results],
        }
        print(json.dumps(diagnostic, ensure_ascii=False))

    context = format_docs([doc for doc, _ in results])

    generated_response = (prompt | llm | StrOutputParser()).invoke(
        {
            "context": context,
            "question": question,
        }
    )

    semantic_cache.store_response(
        question,
        generated_response,
    )

    return generated_response


def retrieve_with_diagnostics(question: str, k: int = 10):
    results = vectorstore.similarity_search_with_score(question, k=k)
    return results

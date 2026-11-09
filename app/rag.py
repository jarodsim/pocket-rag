import os
import json
from dotenv import load_dotenv
from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_cloudflare import ChatCloudflareWorkersAI

load_dotenv()

embeddings = NVIDIAEmbeddings(
    model="nvidia/nemotron-3-embed-1b", api_key=os.getenv("NVIDIA_API_KEY")
)

vectorstore = FAISS.load_local(
    "faiss_index", embeddings, allow_dangerous_deserialization=True
)

llm = ChatCloudflareWorkersAI(
    model_name="@cf/meta/llama-3.1-8b-instruct", temperature=0.1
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
    results = retrieve_with_diagnostics(question, k=10)

    if debug:
        diagnostic = {
            "query": question,
            "retrieved_docs": [doc.page_content[:200] for doc, _ in results],
            "retrieved_count": len(results),
            "scores": [str(round(score, 4)) for _, score in results],
        }
        print(json.dumps(diagnostic))

    docs = [doc for doc, _ in results]
    context = format_docs(docs)

    return (prompt | llm | StrOutputParser()).invoke(
        {"context": context, "question": question}
    )


def retrieve_with_diagnostics(question: str, k: int = 10):
    results = vectorstore.similarity_search_with_score(question, k=k)
    return results

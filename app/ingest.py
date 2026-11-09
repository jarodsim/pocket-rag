import hashlib
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import UnstructuredMarkdownLoader
from langchain_community.vectorstores import FAISS
from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

DOCS_FOLDER = Path("./docs")
INDEX_PATH = "faiss_index"
REGISTRY_PATH = "ingested_registry.json"
EMBEDDINGS = NVIDIAEmbeddings(
    model="nvidia/nemotron-3-embed-1b",
    api_key=os.getenv("NVIDIA_API_KEY"),
)


def hash_file(path: Path) -> str:
    """SHA-256 do conteúdo do arquivo."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_registry() -> dict[str, str]:
    if Path(REGISTRY_PATH).exists():
        return json.loads(Path(REGISTRY_PATH).read_text())
    return {}


def save_registry(registry: dict[str, str]) -> None:
    Path(REGISTRY_PATH).write_text(json.dumps(registry, indent=2))


def split_markdown(path: Path) -> list:
    loader = UnstructuredMarkdownLoader(str(path), mode="single")
    docs = loader.load()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=512, chunk_overlap=50, separators=["\n\n", "\n", ".", " "]
    )
    return splitter.split_documents(docs)


def make_chunk_ids(file_path: str, num_chunks: int) -> list[str]:
    """IDs determinísticos: 'caminho::0', 'caminho::1'..."""
    return [f"{file_path}::{i}" for i in range(num_chunks)]


def main():
    registry = load_registry()
    current_files = {str(p) for p in DOCS_FOLDER.rglob("*.md")}

    if Path(INDEX_PATH).exists():
        vectorstore = FAISS.load_local(
            INDEX_PATH, EMBEDDINGS, allow_dangerous_deserialization=True
        )
    else:
        vectorstore = None

    removed = set(registry) - current_files
    for path in removed:
        ids_to_delete = make_chunk_ids(path, registry[path]["num_chunks"])
        if vectorstore is not None and ids_to_delete:
            vectorstore.delete(ids_to_delete)
        del registry[path]
        print(f"🗑️ Removido do índice: {path}")

    for path in current_files:
        current_hash = hash_file(Path(path))
        entry = registry.get(path)

        if entry and entry["hash"] == current_hash:
            continue

        print(f"📄 Processando: {path}")
        chunks = [
            chunk for chunk in split_markdown(Path(path))
            if chunk.page_content.strip()
        ]
        ids = make_chunk_ids(path, len(chunks))

        if vectorstore is not None and entry:
            old_ids = make_chunk_ids(path, entry["num_chunks"])
            if old_ids:
                vectorstore.delete(old_ids)

        if not chunks:
            print(f"⏭️ Sem conteúdo para indexar: {path}")
        elif vectorstore is None:
            vectorstore = FAISS.from_documents(chunks, EMBEDDINGS, ids=ids)
        else:
            vectorstore.add_documents(chunks, ids=ids)

        registry[path] = {"hash": current_hash, "num_chunks": len(chunks)}

    if vectorstore:
        vectorstore.save_local(INDEX_PATH)
    save_registry(registry)
    print("✅ Ingestão incremental concluída.")


if __name__ == "__main__":
    main()

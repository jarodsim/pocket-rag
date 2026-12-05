"""Offline tests for configurable RAG prompt language and BM25 stopwords."""

from __future__ import annotations

from dataclasses import dataclass, field
import importlib
import sys
import types

import pytest


@dataclass
class _StubDocument:
    page_content: str
    metadata: dict = field(default_factory=dict)

    def model_copy(self, update: dict | None = None):
        meta = dict(self.metadata)
        if update and "metadata" in update:
            meta = dict(update["metadata"])
        return _StubDocument(page_content=self.page_content, metadata=meta)


class _StubPromptTemplate:
    def __init__(self, template: str):
        self.template = template

    @classmethod
    def from_template(cls, template: str):
        return cls(template)

    def __or__(self, other):
        return (self, other)


class _StubParser:
    def __ror__(self, other):
        return (other, self)


def _load_modules(monkeypatch):
    """Load app.config, app.retriever, and app.rag without requiring optional deps."""
    optional_stubs = {
        "langchain_community": {},
        "langchain_community.vectorstores": {"FAISS": type("FAISS", (), {})},
        "langchain_core": {},
        "langchain_core.documents": {"Document": _StubDocument},
        "langchain_core.prompts": {"ChatPromptTemplate": _StubPromptTemplate},
        "langchain_core.output_parsers": {"StrOutputParser": _StubParser},
        "langchain_cloudflare": {
            "ChatCloudflareWorkersAI": type(
                "ChatCloudflareWorkersAI",
                (),
                {"__init__": lambda self, **kw: self.__dict__.update(kw)},
            )
        },
        "langchain_nvidia_ai_endpoints": {
            "NVIDIAEmbeddings": type(
                "NVIDIAEmbeddings",
                (),
                {"__init__": lambda self, **kw: self.__dict__.update(kw)},
            )
        },
        "dotenv": {"load_dotenv": lambda *a, **kw: False},
    }
    for name, attrs in optional_stubs.items():
        if name in sys.modules:
            continue
        try:
            importlib.import_module(name)
        except ModuleNotFoundError:
            mod = types.ModuleType(name)
            for k, v in attrs.items():
                setattr(mod, k, v)
            monkeypatch.setitem(sys.modules, name, mod)

    import app.config as config_mod
    import app.retriever as retriever_mod
    import app.rag as rag_mod

    return config_mod, retriever_mod, rag_mod


@pytest.fixture
def mods(tmp_path, monkeypatch):
    config_mod, retriever_mod, rag_mod = _load_modules(monkeypatch)
    cfg_path = tmp_path / "rag_runtime" / "runtime_config.json"
    monkeypatch.setattr(config_mod, "RUNTIME_CONFIG_PATH", cfg_path)
    config_mod.reset_runtime_config(persist=True, config_path=cfg_path)
    yield config_mod, retriever_mod, rag_mod
    config_mod.reset_runtime_config(persist=False)


def test_language_and_stopword_config_normalization_and_validation(mods):
    config_mod, _, _ = mods
    assert config_mod.normalize_rag_language("PT-BR") == "pt"
    assert config_mod.normalize_rag_language("en-US") == "en"
    assert config_mod.normalize_rag_language("auto") == "auto"
    with pytest.raises(ValueError, match="RAG_LANGUAGE"):
        config_mod.normalize_rag_language("fr")

    assert config_mod.normalize_bm25_stopwords("auto") == "auto"
    assert config_mod.normalize_bm25_stopwords("en,pt") == "pt,en"
    assert config_mod.normalize_bm25_stopwords("both") == "pt,en"
    assert config_mod.normalize_bm25_stopwords("none") == "none"
    with pytest.raises(ValueError, match="BM25_STOPWORDS"):
        config_mod.normalize_bm25_stopwords("de")

    with pytest.raises(ValueError, match="RAG_PROMPT_TEMPLATE"):
        config_mod.update_runtime_config(
            {"RAG_PROMPT_TEMPLATE": "Missing required placeholders"}
        )

    updated = config_mod.update_runtime_config(
        {
            "RAG_LANGUAGE": "en",
            "BM25_STOPWORDS": "en,pt",
            "RAG_PROMPT_TEMPLATE": "Use {context} to answer {question}",
        }
    )
    assert updated["RAG_LANGUAGE"] == "en"
    assert updated["BM25_STOPWORDS"] == "pt,en"
    assert updated["RAG_PROMPT_TEMPLATE"] == "Use {context} to answer {question}"


def test_resolve_stopwords_and_tokenize_modes(mods):
    _, retriever_mod, _ = mods

    pt_sw = retriever_mod.resolve_stopwords("auto", "pt")
    en_sw = retriever_mod.resolve_stopwords("auto", "en")
    both_sw = retriever_mod.resolve_stopwords("auto", "auto")
    none_sw = retriever_mod.resolve_stopwords("none", "pt")

    assert "para" in pt_sw and "the" not in pt_sw
    assert "the" in en_sw and "para" not in en_sw
    assert "para" in both_sw and "the" in both_sw
    assert none_sw == frozenset()

    en_tokens = retriever_mod.tokenize(
        "The quick installation guide for Docker Compose", stopwords=en_sw
    )
    assert "the" not in en_tokens and "for" not in en_tokens
    assert {"quick", "installation", "guide", "docker", "compose"} <= set(en_tokens)

    pt_only_tokens = retriever_mod.tokenize(
        "The quick installation guide for Docker Compose", stopwords=pt_sw
    )
    assert "the" in pt_only_tokens and "for" in pt_only_tokens

    bilingual_tokens = retriever_mod.tokenize(
        "Guia de deployment with Docker para production", stopwords=both_sw
    )
    assert "de" not in bilingual_tokens
    assert "with" not in bilingual_tokens
    assert "para" not in bilingual_tokens
    assert {"guia", "deployment", "docker", "production"} <= set(bilingual_tokens)

    # All-stopword query falls back to unfiltered tokens instead of returning empty.
    assert retriever_mod.tokenize("the and of", stopwords=en_sw) == ["the", "and", "of"]


def test_bm25_index_respects_english_stopwords_and_rebuilds_on_config_change(mods, monkeypatch):
    config_mod, retriever_mod, _ = mods
    doc_cls = retriever_mod.Document
    docs = [
        doc_cls(page_content="The database backup runs in the night", metadata={"chunk_id": "1"}),
        doc_cls(page_content="The the the the the", metadata={"chunk_id": "2"}),
    ]

    bm25_en = retriever_mod.BM25Index(docs, stopwords=retriever_mod.resolve_stopwords("en", "en"))
    results = bm25_en.search("the database backup", k=2)
    assert [d.metadata["chunk_id"] for d, _ in results] == ["1"]

    # Verify VersionedRetriever rebuilds BM25 in memory when BM25_STOPWORDS changes
    # without reloading FAISS from disk.
    class FakeDocstore:
        def __init__(self, items):
            self._items = items

        def search(self, doc_id):
            return self._items[doc_id]

    class FakeStore:
        def __init__(self, items):
            self.docstore = FakeDocstore(items)
            self.index_to_docstore_id = {i: k for i, k in enumerate(items)}
            self.index = types.SimpleNamespace(ntotal=len(items))

    store = FakeStore({"1": docs[0], "2": docs[1]})
    retriever = retriever_mod.VersionedRetriever(embeddings=object())
    load_calls = {"n": 0}
    monkeypatch.setattr(retriever, "_resolve", lambda: ("gen1", None))

    def fake_load(version, folder):
        load_calls["n"] += 1
        return store

    monkeypatch.setattr(retriever, "_load_generation", fake_load)

    _, _, bm25_first = retriever.snapshot_with_bm25()
    assert load_calls["n"] == 1
    assert "the" not in bm25_first.stopwords

    config_mod.update_runtime_config({"BM25_STOPWORDS": "en"})
    _, _, bm25_second = retriever.snapshot_with_bm25()
    assert load_calls["n"] == 1, "FAISS should not be reloaded when only BM25 stopwords change"
    assert bm25_second is not bm25_first
    assert "the" in bm25_second.stopwords


def test_prompt_template_format_docs_and_fallbacks_respect_language(mods):
    _, retriever_mod, rag_mod = mods
    doc_cls = retriever_mod.Document
    doc = doc_cls(
        page_content="Body text",
        metadata={"source_file": "guide.md", "section": "Setup"},
    )

    pt_prompt = rag_mod.build_prompt_template("pt", "")
    en_prompt = rag_mod.build_prompt_template("en", "")
    auto_prompt = rag_mod.build_prompt_template("auto", "")
    custom_prompt = rag_mod.build_prompt_template("pt", "CTX: {context}\nQ: {question}")

    def _tpl(p):
        return p.template if hasattr(p, "template") else p.messages[0].prompt.template

    assert "Responda à pergunta" in _tpl(pt_prompt)
    assert "Answer the question based ONLY" in _tpl(en_prompt)
    assert "same language as the user's question" in _tpl(auto_prompt)
    assert _tpl(custom_prompt) == "CTX: {context}\nQ: {question}"

    assert "[Fonte: guide.md | Seção: Setup]" in rag_mod.format_docs([doc], language="pt")
    assert "[Source: guide.md | Section: Setup]" in rag_mod.format_docs([doc], language="en")
    assert "[Source: guide.md | Section: Setup]" in rag_mod.format_docs([doc], language="auto")

    assert "Não sei" in rag_mod._fallback_message("no_index", "pt")
    assert "I don't know" in rag_mod._fallback_message("no_index", "en")
    assert "I don't know" in rag_mod._fallback_message("no_results", "auto")

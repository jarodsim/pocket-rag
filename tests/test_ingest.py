"""Offline unit tests for app/ingest.py (Markdown chunking, ZIP protection, CRUD, retry)."""

from __future__ import annotations

from dataclasses import dataclass, field
import importlib
import io
from pathlib import Path
import sys
import types
import zipfile

import pytest


@dataclass
class _StubDocument:
    page_content: str
    metadata: dict = field(default_factory=dict)


class _StubMarkdownHeaderTextSplitter:
    """Fallback header splitter used only when langchain_text_splitters is absent."""

    def __init__(self, headers_to_split_on, strip_headers: bool = True):
        self._headers = sorted(headers_to_split_on, key=lambda x: len(x[0]), reverse=True)
        self._strip = strip_headers

    def split_text(self, text: str) -> list[_StubDocument]:
        docs: list[_StubDocument] = []
        current_meta: dict[str, str] = {}
        buf: list[str] = []
        levels = [name for _, name in sorted(self._headers, key=lambda x: len(x[0]))]

        def flush():
            body = "\n".join(buf).strip()
            if body:
                docs.append(_StubDocument(page_content=body, metadata=dict(current_meta)))
            buf.clear()

        for line in text.splitlines():
            matched = None
            for prefix, key in self._headers:
                if line.startswith(prefix + " "):
                    matched = (key, line[len(prefix) + 1 :].strip())
                    break
            if matched:
                flush()
                key, title = matched
                idx = levels.index(key)
                for lower in levels[idx:]:
                    current_meta.pop(lower, None)
                current_meta[key] = title
                if not self._strip:
                    buf.append(line)
            else:
                buf.append(line)
        flush()
        return docs


class _StubRecursiveCharacterTextSplitter:
    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 100, separators=None):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def split_documents(self, docs: list[_StubDocument]) -> list[_StubDocument]:
        out: list[_StubDocument] = []
        step = max(1, self.chunk_size - self.chunk_overlap)
        for doc in docs:
            text = doc.page_content
            if len(text) <= self.chunk_size:
                out.append(_StubDocument(page_content=text, metadata=dict(doc.metadata)))
                continue
            pos = 0
            while pos < len(text):
                piece = text[pos : pos + self.chunk_size]
                out.append(_StubDocument(page_content=piece, metadata=dict(doc.metadata)))
                if pos + self.chunk_size >= len(text):
                    break
                pos += step
        return out


def _load_ingest(monkeypatch):
    optional_stubs = {
        "langchain_community": {},
        "langchain_community.vectorstores": {"FAISS": type("FAISS", (), {})},
        "langchain_core": {},
        "langchain_core.documents": {"Document": _StubDocument},
        "langchain_text_splitters": {
            "MarkdownHeaderTextSplitter": _StubMarkdownHeaderTextSplitter,
            "RecursiveCharacterTextSplitter": _StubRecursiveCharacterTextSplitter,
        },
        "langchain_cloudflare": {
            "ChatCloudflareWorkersAI": type("ChatCloudflareWorkersAI", (), {})
        },
        "langchain_nvidia_ai_endpoints": {
            "NVIDIAEmbeddings": type("NVIDIAEmbeddings", (), {})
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

    import app.ingest as ingest_mod
    import app.metrics as metrics_mod

    monkeypatch.setattr(metrics_mod, "METRICS_ENABLED", False)
    return ingest_mod


@pytest.fixture
def ingest_env(tmp_path, monkeypatch):
    ingest_mod = _load_ingest(monkeypatch)
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    monkeypatch.setattr(ingest_mod, "DOCS_FOLDER", docs_dir)
    monkeypatch.setattr(ingest_mod, "CURRENT", tmp_path / "faiss_index" / "CURRENT")
    monkeypatch.setattr(ingest_mod, "GENERATIONS", tmp_path / "faiss_index" / "generations")
    return ingest_mod, docs_dir


def _make_zip(entries: list[tuple[str, bytes]]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries:
            zf.writestr(name, data)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Markdown chunking
# ---------------------------------------------------------------------------


def test_split_markdown_empty_and_plain_text(ingest_env):
    ingest_mod, docs_dir = ingest_env
    empty_file = docs_dir / "empty.md"
    empty_file.write_text("   \n\t\n", encoding="utf-8")
    assert ingest_mod.split_markdown(empty_file) == []

    plain = docs_dir / "plain.md"
    plain.write_text("Simple paragraph without any headings.", encoding="utf-8")
    chunks = ingest_mod.split_markdown(plain, chunk_size=200, chunk_overlap=20)
    assert len(chunks) == 1
    assert chunks[0].page_content == "Simple paragraph without any headings."
    assert "section" not in chunks[0].metadata


def test_split_markdown_preserves_header_hierarchy_and_splits_long_sections(ingest_env):
    ingest_mod, docs_dir = ingest_env
    md = docs_dir / "guide.md"
    long_para = " ".join(f"word{i}" for i in range(80))
    md.write_text(
        "# Deployment\n\n"
        "## Docker\n\n"
        "### Healthcheck\n\n"
        f"{long_para}\n\n"
        "## Security\n\n"
        "Run as non-root user.\n",
        encoding="utf-8",
    )

    chunks = ingest_mod.split_markdown(md, chunk_size=120, chunk_overlap=20)
    assert len(chunks) >= 3

    health_chunks = [
        c for c in chunks if c.metadata.get("section") == "Deployment > Docker > Healthcheck"
    ]
    assert len(health_chunks) >= 2
    for c in health_chunks:
        assert c.page_content.startswith("[Deployment > Docker > Healthcheck]\n")

    sec_chunks = [
        c for c in chunks if c.metadata.get("section") == "Deployment > Security"
    ]
    assert len(sec_chunks) == 1
    assert "Run as non-root user." in sec_chunks[0].page_content


# ---------------------------------------------------------------------------
# Document import & ZIP protections
# ---------------------------------------------------------------------------


def test_save_imported_documents_handles_md_markdown_bom_cp1252_and_subpath(ingest_env):
    ingest_mod, docs_dir = ingest_env
    bom_crlf = "\ufeff# Title\r\nLine 2\r\n".encode("utf-8")
    cp1252_bytes = "# Ação\r\nCafé".encode("cp1252")

    saved = ingest_mod.save_imported_documents(
        [("intro.markdown", bom_crlf), ("notes/cafe.md", cp1252_bytes)],
        subpath="guides",
        overwrite=True,
    )
    assert saved == ["guides/intro.md", "guides/notes/cafe.md"]
    assert (docs_dir / "guides/intro.md").read_text(encoding="utf-8") == "# Title\nLine 2\n"
    assert (docs_dir / "guides/notes/cafe.md").read_text(encoding="utf-8") == "# Ação\nCafé"

    # overwrite=False blocks replacing an existing file.
    with pytest.raises(ValueError, match="já existe"):
        ingest_mod.save_imported_documents(
            [("intro.md", b"# New")],
            subpath="guides",
            overwrite=False,
        )


@pytest.mark.parametrize(
    "uploads,match",
    [
        ([], "Nenhum arquivo"),
        ([("", b"# x")], "sem nome"),
        ([("notes.txt", b"hello")], "Formato não suportado"),
        ([("bin.md", b"abc\x00def")], "binário"),
        ([("../escape.md", b"# x")], "Caminho inválido"),
        ([(".hidden.md", b"# x")], "Caminho inválido"),
        ([("a::b.md", b"# x")], "Caminho inválido"),
        ([("C:drive.md", b"# x")], "Caminho inválido"),
    ],
)
def test_save_imported_documents_rejects_invalid_uploads(ingest_env, uploads, match):
    ingest_mod, _ = ingest_env
    with pytest.raises(ValueError, match=match):
        ingest_mod.save_imported_documents(uploads)


def test_save_imported_documents_valid_zip_filters_artifacts_and_non_markdown(ingest_env):
    ingest_mod, docs_dir = ingest_env
    payload = _make_zip(
        [
            ("__MACOSX/._note.md", b"junk"),
            (".DS_Store", b"junk"),
            ("folder/.hidden.md", b"# hidden"),
            ("folder/readme.txt", b"ignore txt"),
            ("folder/doc.markdown", b"# Doc\r\nBody"),
            ("top.md", b"# Top"),
        ]
    )

    saved = ingest_mod.save_imported_documents([("bundle.zip", payload)], subpath="imported")
    assert saved == ["imported/folder/doc.md", "imported/top.md"]
    assert (docs_dir / "imported/folder/doc.md").read_text(encoding="utf-8") == "# Doc\nBody"
    assert not (docs_dir / "imported/__MACOSX").exists()


def test_zip_protection_rejects_corrupt_empty_and_too_many_files(ingest_env, monkeypatch):
    ingest_mod, _ = ingest_env

    # Corrupt ZIP
    with pytest.raises(ValueError, match="ZIP inválido ou corrompido"):
        ingest_mod.save_imported_documents([("broken.zip", b"not-a-zip")])

    # ZIP with no .md files
    no_md_zip = _make_zip([("readme.txt", b"only text"), (".hidden.md", b"# ignored")])
    with pytest.raises(ValueError, match="Nenhum documento Markdown"):
        ingest_mod.save_imported_documents([("empty.zip", no_md_zip)])

    # Exceeds _MAX_ZIP_FILES
    monkeypatch.setattr(ingest_mod, "_MAX_ZIP_FILES", 3)
    too_many = _make_zip([(f"f{i}.md", b"# hi") for i in range(4)])
    with pytest.raises(ValueError, match="arquivos demais"):
        ingest_mod.save_imported_documents([("many.zip", too_many)])


@pytest.mark.parametrize(
    "bad_entry",
    [
        "../evil.md",
        "nested/../../escape.md",
        "dir/a::b.md",
        "C:windows.md",
    ],
)
def test_zip_protection_blocks_zip_slip_paths(ingest_env, bad_entry):
    ingest_mod, docs_dir = ingest_env
    malicious_zip = _make_zip([(bad_entry, b"# pwned")])
    with pytest.raises(ValueError, match="Caminho inválido dentro do ZIP"):
        ingest_mod.save_imported_documents([("evil.zip", malicious_zip)])
    assert list(docs_dir.rglob("*.md")) == []


def test_zip_protection_blocks_zip_bomb_per_file_and_total_limits(ingest_env, monkeypatch):
    ingest_mod, docs_dir = ingest_env
    monkeypatch.setattr(ingest_mod, "_MAX_IMPORT_FILE_BYTES", 1024)
    monkeypatch.setattr(ingest_mod, "_MAX_IMPORT_TOTAL_BYTES", 2048)

    # Single highly compressible entry exceeding per-file uncompressed limit.
    single_bomb = _make_zip([("bomb.md", b"A" * 2048)])
    with pytest.raises(ValueError, match="excede"):
        ingest_mod.save_imported_documents([("single_bomb.zip", single_bomb)])

    # Multiple small entries whose combined uncompressed size exceeds total limit.
    multi_bomb = _make_zip(
        [(f"part{i}.md", b"B" * 900) for i in range(3)]  # 2700 > 2048
    )
    with pytest.raises(ValueError, match="tamanho total descompactado excede"):
        ingest_mod.save_imported_documents([("multi_bomb.zip", multi_bomb)])

    assert list(docs_dir.rglob("*.md")) == []


def test_document_read_list_and_delete_cleans_empty_dirs(ingest_env):
    ingest_mod, docs_dir = ingest_env
    ingest_mod.save_imported_documents(
        [("sub/a.md", b"# A"), ("sub/b.md", b"# B"), ("root.md", b"# R")]
    )
    assert ingest_mod.count_documents() == 3

    listing = ingest_mod.list_documents()
    assert listing["total_files"] == 3
    assert listing["folders"] == ["sub"]

    content = ingest_mod.read_document_content("sub/a.md")
    assert content["path"] == "sub/a.md"
    assert content["content"] == "# A"

    with pytest.raises(FileNotFoundError):
        ingest_mod.read_document_content("sub/missing.md")

    deleted_path, deleted_count = ingest_mod.delete_document_target("sub")
    assert (deleted_path, deleted_count) == ("sub", 2)
    assert not (docs_dir / "sub").exists()
    assert ingest_mod.count_documents() == 1


# ---------------------------------------------------------------------------
# Embedding batching & retry/backoff
# ---------------------------------------------------------------------------


def test_embed_documents_with_retry_batches_retries_transient_and_fails_fast_on_400(
    ingest_env, monkeypatch
):
    ingest_mod, _ = ingest_env
    sleeps: list[float] = []
    monkeypatch.setattr(ingest_mod.time, "sleep", lambda s: sleeps.append(s))

    class FlakyEmbeddings:
        max_batch_size = 2

        def __init__(self):
            self.calls = 0

        def embed_documents(self, batch):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("HTTP 429 Too Many Requests")
            return [[float(len(t)), 1.0] for t in batch]

    vectors = ingest_mod.embed_documents_with_retry(
        FlakyEmbeddings(), ["a", "bb", "ccc"], max_retries=3, base_delay=0.1, max_delay=1.0
    )
    assert vectors == [[1.0, 1.0], [2.0, 1.0], [3.0, 1.0]]
    assert len(sleeps) == 1

    # Non-retryable 400 error must NOT sleep or retry.
    sleeps.clear()

    class BadRequestEmbeddings:
        def embed_documents(self, batch):
            raise RuntimeError("HTTP 400 Bad Request")

    with pytest.raises(RuntimeError, match="400"):
        ingest_mod.embed_documents_with_retry(BadRequestEmbeddings(), ["x"], max_retries=3)
    assert sleeps == []

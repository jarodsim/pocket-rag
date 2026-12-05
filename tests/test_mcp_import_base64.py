"""Unit tests for strict base64 validation and payload limits in MCP import_documents."""

from __future__ import annotations

import base64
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
    def __init__(self, template: str = ""):
        self.template = template

    @classmethod
    def from_template(cls, template: str):
        return cls(template)

    def __or__(self, other):
        return (self, other)


class _StubMarkdownHeaderTextSplitter:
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


def _load_mcp_server(monkeypatch):
    """Import mcp_server even if optional LangChain/FastMCP dependencies are absent."""
    optional_stubs = {
        "langchain_community": {},
        "langchain_community.vectorstores": {"FAISS": type("FAISS", (), {})},
        "langchain_core": {},
        "langchain_core.documents": {"Document": _StubDocument},
        "langchain_core.prompts": {"ChatPromptTemplate": _StubPromptTemplate},
        "langchain_core.output_parsers": {
            "StrOutputParser": type(
                "StrOutputParser",
                (),
                {"__ror__": lambda self, other: (other, self)},
            )
        },
        "langchain_text_splitters": {
            "MarkdownHeaderTextSplitter": _StubMarkdownHeaderTextSplitter,
            "RecursiveCharacterTextSplitter": _StubRecursiveCharacterTextSplitter,
        },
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

    import mcp_server

    return mcp_server


def _import_tool(mcp_server):
    return getattr(mcp_server.import_documents, "fn", mcp_server.import_documents)


def test_decode_base64_uploads_accepts_valid_payloads(monkeypatch):
    mcp_server = _load_mcp_server(monkeypatch)
    raw1 = b"# Hello\nWorld\n"
    raw2 = b"# Second\nDoc"
    uploads = mcp_server._decode_base64_uploads(
        [
            {"filename": "a.md", "content": base64.b64encode(raw1).decode("ascii")},
            {"filename": "b.md", "content": base64.b64encode(raw2).decode("ascii")},
        ]
    )
    assert uploads == [("a.md", raw1), ("b.md", raw2)]


@pytest.mark.parametrize(
    "bad_content",
    [
        "SGVsbG8!@#",  # invalid characters silently dropped without validate=True
        "SGVs bG8=",  # embedded whitespace
        "SGVsbG8=\n",  # trailing newline
        "SGVsbG8",  # invalid length / missing padding
        "====",  # invalid padding only
        "áéíó",  # non-ASCII
    ],
)
def test_decode_base64_uploads_rejects_invalid_base64_strictly(monkeypatch, bad_content):
    mcp_server = _load_mcp_server(monkeypatch)
    with pytest.raises(ValueError, match="Invalid base64 content"):
        mcp_server._decode_base64_uploads(
            [{"filename": "bad.md", "content": bad_content}]
        )


def test_decode_base64_uploads_rejects_oversized_file_before_decoding(monkeypatch):
    mcp_server = _load_mcp_server(monkeypatch)
    decode_calls = []
    real_decode = base64.b64decode

    def spy_decode(*args, **kwargs):
        decode_calls.append(args)
        return real_decode(*args, **kwargs)

    monkeypatch.setattr(mcp_server.base64, "b64decode", spy_decode)

    oversized_b64 = base64.b64encode(b"x" * 17).decode("ascii")
    with pytest.raises(ValueError, match="exceeds the 16 byte limit"):
        mcp_server._decode_base64_uploads(
            [{"filename": "big.md", "content": oversized_b64}],
            max_file_bytes=16,
            max_total_bytes=64,
        )
    assert decode_calls == [], "b64decode must not run when payload exceeds limit"


def test_decode_base64_uploads_rejects_oversized_batch_before_decoding_overflow(monkeypatch):
    mcp_server = _load_mcp_server(monkeypatch)
    decode_calls = []
    real_decode = base64.b64decode

    def spy_decode(*args, **kwargs):
        decode_calls.append(args)
        return real_decode(*args, **kwargs)

    monkeypatch.setattr(mcp_server.base64, "b64decode", spy_decode)

    chunk_b64 = base64.b64encode(b"a" * 10).decode("ascii")
    with pytest.raises(ValueError, match="Total base64 payload exceeds"):
        mcp_server._decode_base64_uploads(
            [
                {"filename": "1.md", "content": chunk_b64},
                {"filename": "2.md", "content": chunk_b64},
                {"filename": "3.md", "content": chunk_b64},
            ],
            max_file_bytes=16,
            max_total_bytes=25,
        )
    # First two (20 bytes) decoded; third (30 > 25) rejected prior to decoding.
    assert len(decode_calls) == 2


def test_decode_base64_uploads_allows_many_padded_small_files_within_total_limit(monkeypatch):
    mcp_server = _load_mcp_server(monkeypatch)
    # Four 1-byte files ("YQ==" is 4 chars each = 16 chars) should fit in a 4-byte total limit.
    one_byte = base64.b64encode(b"a").decode("ascii")
    uploads = mcp_server._decode_base64_uploads(
        [{"filename": f"{i}.md", "content": one_byte} for i in range(4)],
        max_file_bytes=4,
        max_total_bytes=4,
    )
    assert len(uploads) == 4
    assert all(data == b"a" for _, data in uploads)


@pytest.mark.parametrize(
    "bad_files",
    [
        [],
        ["not-a-dict"],
        [{"filename": "", "content": "YQ=="}],
        [{"filename": "   ", "content": "YQ=="}],
        [{"filename": "a.md", "content": ""}],
        [{"filename": "a.md", "content": 12345}],
    ],
)
def test_decode_base64_uploads_rejects_malformed_entries(monkeypatch, bad_files):
    mcp_server = _load_mcp_server(monkeypatch)
    with pytest.raises(ValueError):
        mcp_server._decode_base64_uploads(bad_files)


def test_import_documents_tool_rejects_invalid_base64_without_touching_disk(
    tmp_path, monkeypatch
):
    mcp_server = _load_mcp_server(monkeypatch)
    called = []
    monkeypatch.setattr(
        mcp_server,
        "save_imported_documents",
        lambda *a, **kw: called.append((a, kw)),
    )
    import app.config as config_mod

    monkeypatch.setattr(config_mod, "LOCK_PATH", tmp_path / "ingest.lock")

    with pytest.raises(ValueError, match="Invalid base64 content"):
        _import_tool(mcp_server)(
            [{"filename": "bad.md", "content": "SGVsbG8***"}],
            auto_ingest=False,
        )
    assert called == []


def test_import_documents_tool_enforces_admin_role(monkeypatch):
    mcp_server = _load_mcp_server(monkeypatch)
    from app.mcp_auth import reset_current_role, set_current_role

    tok = set_current_role("readonly")
    try:
        with pytest.raises(PermissionError, match="import_documents"):
            _import_tool(mcp_server)(
                [{"filename": "a.md", "content": "SGVsbG8="}],
                auto_ingest=False,
            )
    finally:
        reset_current_role(tok)

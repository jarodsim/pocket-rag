"""Offline unit tests for app/storage.py (atomic writes, validation, commit, rollback)."""

from __future__ import annotations

from dataclasses import dataclass, field
import importlib
import json
from pathlib import Path
import pickle
import sys
import types

import pytest


@dataclass
class _StubDocument:
    page_content: str
    metadata: dict = field(default_factory=dict)


class _StubDocstore:
    def __init__(self, docs: dict[str, _StubDocument]):
        self._dict = dict(docs)

    def search(self, doc_id: str):
        return self._dict.get(doc_id, f"ID {doc_id} not found.")


class _StubIndex:
    def __init__(self, ntotal: int):
        self.ntotal = ntotal


class _StubFAISS:
    def __init__(
        self,
        docs: dict[str, _StubDocument],
        mapping: dict[int, str] | None = None,
        ntotal: int | None = None,
    ):
        self.docstore = _StubDocstore(docs)
        self.index_to_docstore_id = (
            dict(mapping)
            if mapping is not None
            else {i: doc_id for i, doc_id in enumerate(docs)}
        )
        self.index = _StubIndex(
            len(self.index_to_docstore_id) if ntotal is None else ntotal
        )

    def save_local(self, folder: str) -> None:
        dest = Path(folder)
        dest.mkdir(parents=True, exist_ok=True)
        payload = {
            "docs": [
                (doc_id, doc.page_content, dict(doc.metadata))
                for doc_id, doc in self.docstore._dict.items()
            ],
            "mapping": dict(self.index_to_docstore_id),
            "ntotal": self.index.ntotal,
        }
        (dest / "index.faiss").write_bytes(b"FAKEFAISS")
        (dest / "index.pkl").write_bytes(pickle.dumps(payload))

    @classmethod
    def load_local(
        cls,
        folder: str,
        embeddings,
        allow_dangerous_deserialization: bool = False,
    ) -> "_StubFAISS":
        src = Path(folder)
        raw = pickle.loads((src / "index.pkl").read_bytes())
        docs = {
            doc_id: _StubDocument(page_content=text, metadata=meta)
            for doc_id, text, meta in raw["docs"]
        }
        return cls(docs=docs, mapping=raw["mapping"], ntotal=raw["ntotal"])


def _load_storage(monkeypatch):
    optional_stubs = {
        "langchain_community": {},
        "langchain_community.vectorstores": {"FAISS": _StubFAISS},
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

    import app.storage as storage_mod

    return storage_mod


@pytest.fixture
def storage_env(tmp_path, monkeypatch):
    storage_mod = _load_storage(monkeypatch)
    generations = tmp_path / "faiss_index" / "generations"
    current = tmp_path / "faiss_index" / "CURRENT"
    previous = tmp_path / "faiss_index" / "PREVIOUS"
    monkeypatch.setattr(storage_mod, "GENERATIONS", generations)
    monkeypatch.setattr(storage_mod, "CURRENT", current)
    monkeypatch.setattr(storage_mod, "PREVIOUS", previous)
    monkeypatch.setattr(storage_mod, "FAISS", _StubFAISS)
    return storage_mod, generations, current, previous


def _make_store_and_registry(file_key: str = "docs/a.md", chunks: int = 2):
    docs = {
        f"{file_key}::{i}": _StubDocument(
            page_content=f"chunk {i}",
            metadata={"source_file": file_key, "chunk_id": f"{file_key}::{i}"},
        )
        for i in range(chunks)
    }
    registry = {file_key: {"hash": "abc123", "num_chunks": chunks}}
    return _StubFAISS(docs), registry


def test_atomic_writes_create_files_without_leaving_temp_files(tmp_path, monkeypatch):
    storage_mod = _load_storage(monkeypatch)
    json_target = tmp_path / "nested" / "data.json"
    text_target = tmp_path / "nested" / "note.txt"

    storage_mod.write_json_atomic(json_target, {"ok": True, "accent": "ação"})
    storage_mod.write_text_atomic(text_target, "hello\n")

    assert json.loads(json_target.read_text(encoding="utf-8")) == {
        "ok": True,
        "accent": "ação",
    }
    assert text_target.read_text(encoding="utf-8") == "hello\n"
    assert not any(p.name.endswith(".tmp") for p in json_target.parent.iterdir())

    # Failed serialization must not leave stray temp files or overwrite existing file.
    with pytest.raises(TypeError):
        storage_mod.write_json_atomic(json_target, {"bad": object()})
    assert json.loads(json_target.read_text(encoding="utf-8"))["ok"] is True
    assert not any(p.name.endswith(".tmp") for p in json_target.parent.iterdir())


def test_read_pointer_and_sha256(tmp_path, monkeypatch):
    storage_mod = _load_storage(monkeypatch)
    ptr = tmp_path / "CURRENT"
    assert storage_mod.read_pointer(ptr) is None

    ptr.write_text("gen123\n", encoding="utf-8")
    assert storage_mod.read_pointer(ptr) == "gen123"
    assert len(storage_mod.sha256(ptr)) == 64

    for bad in ("", "   ", ".", "..", "../escape", "sub/gen"):
        ptr.write_text(bad, encoding="utf-8")
        with pytest.raises(ValueError, match="Ponteiro de geração inválido"):
            storage_mod.read_pointer(ptr)


def test_read_registry_validates_schema(tmp_path, monkeypatch):
    storage_mod = _load_storage(monkeypatch)
    reg = tmp_path / "registry.json"

    reg.write_text(json.dumps({"docs/a.md": {"hash": "h", "num_chunks": 2}}), encoding="utf-8")
    assert storage_mod.read_registry(reg) == {"docs/a.md": {"hash": "h", "num_chunks": 2}}

    for bad_payload in (
        ["not", "a", "dict"],
        {"docs/a.md": {"hash": 123, "num_chunks": 1}},
        {"docs/a.md": {"hash": "h", "num_chunks": -1}},
        {"docs/a.md": "invalid"},
    ):
        reg.write_text(json.dumps(bad_payload), encoding="utf-8")
        with pytest.raises(ValueError, match="Registro inválido"):
            storage_mod.read_registry(reg)


def test_classify_ids_and_validate_registry_handle_legacy_and_broken(monkeypatch):
    storage_mod = _load_storage(monkeypatch)
    docs = {
        "docs/a.md::0": _StubDocument("a0", {"source_file": "docs/a.md"}),
        "docs/legacy.md/0": _StubDocument("l0", {}),
        "orphan-id": _StubDocument("x", {}),
    }
    store = _StubFAISS(docs)
    by_file, unknown = storage_mod.classify_ids(store, {"docs/a.md", "docs/legacy.md"})
    assert by_file == {"docs/a.md": ["docs/a.md::0"], "docs/legacy.md": ["docs/legacy.md/0"]}
    assert unknown == ["orphan-id"]

    with pytest.raises(ValueError, match="sem source_file/ID reconhecido"):
        storage_mod.validate_registry({}, by_file, unknown)

    registry = {
        "docs/a.md": {"hash": "h1", "num_chunks": 1},
        "docs/legacy.md": {"hash": "h2", "num_chunks": 3},  # mismatch (actual 1)
        "docs/missing.md": {"hash": "h3", "num_chunks": 1},  # missing in FAISS
    }
    broken = storage_mod.validate_registry(registry, by_file, [])
    assert broken == {"docs/legacy.md", "docs/missing.md"}


def test_load_faiss_integrity_checks(tmp_path, monkeypatch):
    storage_mod = _load_storage(monkeypatch)
    monkeypatch.setattr(storage_mod, "FAISS", _StubFAISS)

    empty_dir = tmp_path / "missing"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError):
        storage_mod.load_faiss(empty_dir, embeddings=object())

    # Mismatched position mapping (ntotal != len(mapping))
    bad_pos = tmp_path / "bad_pos"
    _StubFAISS(
        {"a": _StubDocument("t", {})},
        mapping={0: "a"},
        ntotal=2,
    ).save_local(str(bad_pos))
    with pytest.raises(ValueError, match="mapeamento de posições inconsistente"):
        storage_mod.load_faiss(bad_pos, embeddings=object())

    # Duplicate doc IDs
    dup_ids = tmp_path / "dup_ids"
    _StubFAISS(
        {"a": _StubDocument("t", {})},
        mapping={0: "a", 1: "a"},
        ntotal=2,
    ).save_local(str(dup_ids))
    with pytest.raises(ValueError, match="IDs duplicados"):
        storage_mod.load_faiss(dup_ids, embeddings=object())

    # Docstore missing referenced doc_id
    missing_doc = tmp_path / "missing_doc"
    _StubFAISS(
        {},
        mapping={0: "ghost"},
        ntotal=1,
    ).save_local(str(missing_doc))
    with pytest.raises(ValueError, match="docstore não contém"):
        storage_mod.load_faiss(missing_doc, embeddings=object())


def test_save_faiss_atomic_swaps_and_rolls_back_on_rename_failure(tmp_path, monkeypatch):
    storage_mod = _load_storage(monkeypatch)
    monkeypatch.setattr(storage_mod, "FAISS", _StubFAISS)

    target = tmp_path / "cache_store"
    old_store, _ = _make_store_and_registry("docs/old.md", chunks=1)
    old_store.save_local(str(target))

    new_store, _ = _make_store_and_registry("docs/new.md", chunks=2)
    storage_mod.save_faiss_atomic(new_store, target, embeddings=object())
    loaded = storage_mod.load_faiss(target, embeddings=object())
    assert loaded.index.ntotal == 2
    assert not any(".tmp-" in p.name or ".bak-" in p.name for p in tmp_path.iterdir())

    # Simulate failure during staging.rename(target) -> backup must be restored.
    third_store, _ = _make_store_and_registry("docs/third.md", chunks=3)
    orig_rename = Path.rename

    def failing_rename(self, dst):
        if ".tmp-" in self.name and dst == target:
            raise OSError("simulated rename failure")
        return orig_rename(self, dst)

    monkeypatch.setattr(Path, "rename", failing_rename)
    with pytest.raises(OSError, match="simulated rename failure"):
        storage_mod.save_faiss_atomic(third_store, target, embeddings=object())

    monkeypatch.setattr(Path, "rename", orig_rename)
    restored = storage_mod.load_faiss(target, embeddings=object())
    assert restored.index.ntotal == 2
    assert not any(".tmp-" in p.name or ".bak-" in p.name for p in tmp_path.iterdir())


def test_commit_publishes_generations_and_tracks_current_and_previous(storage_env):
    storage_mod, generations, current, previous = storage_env
    emb = object()

    # Initial load_state with no CURRENT returns empty state + clear_cache=True.
    vs0, reg0, clear0, active0 = storage_mod.load_state(emb)
    assert (vs0, reg0, clear0, active0) == (None, {}, True, None)

    store1, reg1 = _make_store_and_registry("docs/one.md", chunks=2)
    gen1 = storage_mod.commit(store1, reg1, {"old-id"}, False, emb)
    assert current.read_text(encoding="utf-8").strip() == gen1.name
    assert not previous.exists()
    pending1 = json.loads((gen1 / "pending_cache.json").read_text(encoding="utf-8"))
    assert pending1 == {"source_ids": ["old-id"], "clear_all": False}

    loaded_vs, loaded_reg, clear_flag, active = storage_mod.load_state(emb)
    assert loaded_vs is not None and loaded_vs.index.ntotal == 2
    assert loaded_reg == reg1
    assert clear_flag is False
    assert active == gen1

    # Second commit shifts gen1 to PREVIOUS and updates CURRENT to gen2.
    store2, reg2 = _make_store_and_registry("docs/two.md", chunks=3)
    gen2 = storage_mod.commit(store2, reg2, {"docs/one.md::0"}, False, emb)
    assert current.read_text(encoding="utf-8").strip() == gen2.name
    assert previous.read_text(encoding="utf-8").strip() == gen1.name


def test_commit_empty_snapshot_and_rejects_inconsistent_registry(storage_env):
    storage_mod, generations, current, _ = storage_env
    emb = object()

    # Empty snapshot with non-zero registry must fail without moving CURRENT.
    with pytest.raises(ValueError, match="Snapshot vazio inconsistente"):
        storage_mod.commit(
            None,
            {"docs/a.md": {"hash": "h", "num_chunks": 1}},
            set(),
            True,
            emb,
        )
    assert not current.exists()

    # Valid empty snapshot succeeds and writes empty.json.
    gen_empty = storage_mod.commit(None, {}, set(), True, emb)
    assert (gen_empty / "empty.json").is_file()
    vs, reg, clear_flag, active = storage_mod.load_state(emb)
    assert vs is None
    assert reg == {}
    assert clear_flag is False
    assert active == gen_empty

    # Non-empty store with wrong registry count must fail and preserve prior CURRENT.
    bad_store, _ = _make_store_and_registry("docs/a.md", chunks=2)
    with pytest.raises(ValueError, match="inconsistente com seu registro"):
        storage_mod.commit(
            bad_store,
            {"docs/a.md": {"hash": "h", "num_chunks": 5}},
            set(),
            False,
            emb,
        )
    assert current.read_text(encoding="utf-8").strip() == gen_empty.name


def test_load_state_rolls_back_to_previous_when_current_is_corrupted(storage_env):
    storage_mod, generations, current, previous = storage_env
    emb = object()

    store1, reg1 = _make_store_and_registry("docs/one.md", chunks=2)
    gen1 = storage_mod.commit(store1, reg1, set(), False, emb)

    store2, reg2 = _make_store_and_registry("docs/two.md", chunks=3)
    gen2 = storage_mod.commit(store2, reg2, set(), False, emb)

    # Corrupt gen2 by removing its index.faiss file.
    (gen2 / "index.faiss").unlink()

    vs, reg, requires_cache_clear, active = storage_mod.load_state(emb)
    assert vs is not None and vs.index.ntotal == 2
    assert reg == reg1
    assert requires_cache_clear is True
    assert active == gen1
    assert current.read_text(encoding="utf-8").strip() == gen1.name


def test_load_state_raises_when_current_corrupted_and_no_previous(storage_env):
    storage_mod, generations, current, previous = storage_env
    emb = object()

    store1, reg1 = _make_store_and_registry("docs/one.md", chunks=1)
    gen1 = storage_mod.commit(store1, reg1, set(), False, emb)
    (gen1 / "registry.json").write_text("{corrupt", encoding="utf-8")
    assert not previous.exists()

    with pytest.raises(RuntimeError, match="Sem geração anterior recuperável"):
        storage_mod.load_state(emb)


def test_cleanup_old_generations_keeps_current_and_previous(storage_env):
    storage_mod, generations, current, previous = storage_env
    emb = object()

    gen1 = storage_mod.commit(*_make_store_and_registry("docs/1.md", 1), set(), False, emb)
    gen2 = storage_mod.commit(*_make_store_and_registry("docs/2.md", 1), set(), False, emb)
    gen3 = storage_mod.commit(*_make_store_and_registry("docs/3.md", 1), set(), False, emb)
    stray = generations / "abandoned-staging"
    stray.mkdir()

    removed = storage_mod.cleanup_old_generations()
    assert set(removed) == {gen1.name, "abandoned-staging"}
    assert not gen1.exists()
    assert not stray.exists()
    assert gen2.exists()  # PREVIOUS
    assert gen3.exists()  # CURRENT

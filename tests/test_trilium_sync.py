import json
from concurrent.futures import ThreadPoolExecutor
from threading import Event

from filelock import FileLock
import pytest

from app.trilium_sync import sync_once


class Source:
    url = "http://localhost:1234"
    label = "ragSource"

    def __init__(self, notes):
        self.notes = notes

    def snapshot(self):
        return self.notes.copy()


def run(tmp_path, notes, ingest, *, dry_run=False, source=None):
    return sync_once(
        source or Source(notes), docs=tmp_path / "docs", state=tmp_path / "runtime" / "trilium.json",
        ingest_lock=tmp_path / "runtime" / "ingest.lock",
        sync_lock=tmp_path / "runtime" / "sync.lock", ingest_fn=ingest, dry_run=dry_run,
    )


def test_first_sync_writes_note_and_ingests_once(tmp_path):
    calls = []
    assert run(tmp_path, {"note1234": "# First\n"}, lambda: calls.append(1)) == {"added": 1, "updated": 0, "removed": 0, "ingested": True}
    assert (tmp_path / "docs/trilium/note1234.md").read_text() == "# First\n"
    assert calls == [1]
    manifest = json.loads((tmp_path / "runtime/trilium.json").read_text())
    assert manifest["managed_ids"] == ["note1234"] and manifest["pending"] is False


def test_noop_does_not_rewrite_or_ingest(tmp_path):
    run(tmp_path, {"note1234": "# First\n"}, lambda: None)
    file = tmp_path / "docs/trilium/note1234.md"
    before = file.stat().st_mtime_ns
    assert run(tmp_path, {"note1234": "# First\n"}, lambda: pytest.fail("unnecessary ingest"))["ingested"] is False
    assert file.stat().st_mtime_ns == before


def test_update_and_removal_only_affect_managed_note(tmp_path):
    run(tmp_path, {"note1234": "# One\n"}, lambda: None)
    manual = tmp_path / "docs/trilium/manual.md"
    manual.write_text("manual")
    changes = []
    assert run(tmp_path, {"note1234": "# Two\n"}, lambda: changes.append(1))["updated"] == 1
    assert (tmp_path / "docs/trilium/note1234.md").read_text() == "# Two\n"
    assert run(tmp_path, {}, lambda: changes.append(1))["removed"] == 1
    assert not (tmp_path / "docs/trilium/note1234.md").exists()
    assert manual.read_text() == "manual"
    assert changes == [1, 1]


def test_failed_ingest_keeps_pending_and_retries_even_when_bytes_match(tmp_path):
    def broken():
        raise RuntimeError("failed")
    with pytest.raises(RuntimeError, match="failed"):
        run(tmp_path, {"note1234": "# One\n"}, broken)
    manifest = json.loads((tmp_path / "runtime/trilium.json").read_text())
    assert manifest["pending"] is True and manifest["managed_ids"] == ["note1234"]
    calls = []
    result = run(tmp_path, {"note1234": "# One\n"}, lambda: calls.append(1))
    assert result["ingested"] and calls == [1]


def test_new_note_missing_after_failed_ingest_is_removed_safely(tmp_path):
    with pytest.raises(RuntimeError):
        run(tmp_path, {"note1234": "# One\n"}, lambda: (_ for _ in ()).throw(RuntimeError()))
    assert run(tmp_path, {}, lambda: None)["removed"] == 1
    assert not (tmp_path / "docs/trilium/note1234.md").exists()


def test_dry_run_is_strictly_read_only_in_empty_workspace(tmp_path):
    result = run(tmp_path, {"note1234": "# One\n"}, lambda: pytest.fail("ingestion"), dry_run=True)
    assert result["added"] == 1 and not result["ingested"]
    assert list(tmp_path.iterdir()) == []


def test_missing_manifest_does_not_adopt_existing_file(tmp_path):
    file = tmp_path / "docs/trilium/note1234.md"
    file.parent.mkdir(parents=True)
    file.write_text("manual")
    with pytest.raises(ValueError, match="colisão"):
        run(tmp_path, {"note1234": "# One\n"}, lambda: pytest.fail("ingestion"))
    assert file.read_text() == "manual"
    assert not (tmp_path / "runtime/trilium.json").exists()


def test_invalid_manifest_and_changed_origin_fail_closed(tmp_path):
    state = tmp_path / "runtime/trilium.json"
    state.parent.mkdir()
    state.write_text("not JSON")
    with pytest.raises(ValueError, match="Manifesto"):
        run(tmp_path, {}, lambda: pytest.fail("ingestion"))
    state.write_text(json.dumps({"version": True, "url": Source.url, "label": Source.label,
                                 "managed_ids": [], "pending": False, "last_success": None}))
    with pytest.raises(ValueError, match="Manifesto"):
        run(tmp_path, {}, lambda: pytest.fail("ingestion"))
    state.unlink()
    run(tmp_path, {}, lambda: None)
    other = Source({})
    other.url = "http://different"
    with pytest.raises(ValueError, match="origem"):
        run(tmp_path, {}, lambda: pytest.fail("ingestion"), source=other)


def test_symlink_target_is_rejected(tmp_path):
    outside = tmp_path / "outside.md"
    outside.write_text("outside")
    target = tmp_path / "docs/trilium/note1234.md"
    target.parent.mkdir(parents=True)
    target.symlink_to(outside)
    with pytest.raises(ValueError, match="symlink"):
        run(tmp_path, {"note1234": "# One\n"}, lambda: pytest.fail("ingestion"))
    assert outside.read_text() == "outside"


def test_invalid_source_id_aborts_without_local_writes(tmp_path):
    with pytest.raises(ValueError, match="ID"):
        run(tmp_path, {"../../oops": "# One\n"}, lambda: pytest.fail("ingestion"))
    assert not (tmp_path / "docs").exists()
    assert not (tmp_path / "runtime/trilium.json").exists()


def test_failed_remote_snapshot_keeps_existing_mirror(tmp_path):
    run(tmp_path, {"note1234": "# One\n"}, lambda: None)
    class BadSource(Source):
        def snapshot(self):
            raise RuntimeError("offline")
    with pytest.raises(RuntimeError, match="offline"):
        run(tmp_path, {}, lambda: pytest.fail("ingestion"), source=BadSource({}))
    assert (tmp_path / "docs/trilium/note1234.md").read_text() == "# One\n"


def test_final_manifest_failure_keeps_pending(tmp_path, monkeypatch):
    import app.trilium_sync as sync
    real = sync.write_json_atomic
    calls = []
    def fail_final(path, payload):
        calls.append(payload)
        if len(calls) == 2:
            raise OSError("disk failed")
        real(path, payload)
    monkeypatch.setattr(sync, "write_json_atomic", fail_final)
    with pytest.raises(OSError, match="disk failed"):
        run(tmp_path, {"note1234": "# One\n"}, lambda: None)
    assert json.loads((tmp_path / "runtime/trilium.json").read_text())["pending"] is True


def test_sync_lock_serializes_remote_fetches(tmp_path):
    entered = Event()
    class Observed(Source):
        def snapshot(self):
            entered.set()
            return {}
    lock_path = tmp_path / "runtime/sync.lock"
    lock_path.parent.mkdir()
    with ThreadPoolExecutor(max_workers=1) as pool:
        with FileLock(str(lock_path)):
            future = pool.submit(run, tmp_path, {}, lambda: None, source=Observed({}))
            assert not entered.wait(0.15)
        assert future.result(timeout=5)["ingested"] is False
    assert entered.is_set()


def test_dry_run_on_existing_workspace_does_not_touch_mirror_or_state(tmp_path):
    run(tmp_path, {"note1234": "# Old\n"}, lambda: None)
    doc = tmp_path / "docs/trilium/note1234.md"
    state = tmp_path / "runtime/trilium.json"
    before = (doc.read_bytes(), state.read_bytes(), doc.stat().st_mtime_ns, state.stat().st_mtime_ns)
    result = run(tmp_path, {}, lambda: pytest.fail("ingestion"), dry_run=True)
    assert result["removed"] == 1 and not result["ingested"]
    assert (doc.read_bytes(), state.read_bytes(), doc.stat().st_mtime_ns, state.stat().st_mtime_ns) == before


def test_dry_run_lists_note_ids_without_content(tmp_path):
    run(tmp_path, {"oldnote1": "sensitive old"}, lambda: None)
    report = run(tmp_path, {"newnote1": "sensitive new"},
                 lambda: pytest.fail("ingestion"), dry_run=True)
    assert report["details"] == {"added": ["newnote1"], "updated": [], "removed": ["oldnote1"]}
    assert "sensitive" not in str(report)

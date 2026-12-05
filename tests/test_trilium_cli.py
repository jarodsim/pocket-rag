import json
import logging
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import subprocess
import sys
import threading

from app import trilium_sync


def test_help_does_not_require_credentials(tmp_path):
    result = subprocess.run([sys.executable, "-m", "app.trilium_sync", "--help"],
                            cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True)
    assert result.returncode == 0
    assert "--once" in result.stdout and "--dry-run" in result.stdout
    assert "TRILIUM_TOKEN" not in result.stdout


def test_invalid_configuration_does_not_log_token(monkeypatch, caplog):
    monkeypatch.setenv("TRILIUM_URL", "https://evil.example/?secret=yes")
    monkeypatch.setenv("TRILIUM_TOKEN", "supersecret")
    with caplog.at_level(logging.ERROR):
        assert trilium_sync.main(["--once"]) == 2
    assert "supersecret" not in caplog.text


def test_missing_token_rejected_even_in_dry_run(monkeypatch, caplog):
    monkeypatch.setenv("TRILIUM_URL", "http://127.0.0.1:1")
    monkeypatch.setenv("TRILIUM_TOKEN", "")
    with caplog.at_level(logging.ERROR):
        assert trilium_sync.main(["--once", "--dry-run"]) == 2
    assert "Ciclo interrompido" not in caplog.text


def test_manifest_mismatch_reports_safe_reason(tmp_path, monkeypatch, caplog):
    from app import trilium_client
    state = tmp_path / "trilium.json"
    state.write_text(json.dumps({"version": 1, "url": "http://localhost:4321",
                                 "label": "old-label", "managed_ids": [],
                                 "pending": False, "last_success": None}))
    class Source:
        url = "http://localhost:4321"
        label = "ragSource"
        def __init__(self, *args, **kwargs):
            pass
        def snapshot(self):
            raise AssertionError("remote must not be read")
    monkeypatch.setattr(trilium_client, "TriliumClient", Source)
    monkeypatch.setenv("TRILIUM_URL", Source.url)
    monkeypatch.setenv("TRILIUM_LABEL", Source.label)
    monkeypatch.setenv("TRILIUM_TOKEN", "supersecret")
    monkeypatch.setenv("TRILIUM_STATE_PATH", str(state))
    with caplog.at_level(logging.ERROR):
        assert trilium_sync.main(["--once", "--dry-run"]) == 1
    assert "origem ou label" in caplog.text
    assert "supersecret" not in caplog.text
    assert json.loads(state.read_text())["label"] == "old-label"


def test_manual_and_dry_run_use_same_snapshot_without_real_writes(tmp_path, monkeypatch, caplog):
    from app import trilium_client
    class Source:
        url = "http://localhost:4321"
        label = "ragSource"
        def __init__(self, *args, **kwargs):
            pass
        def snapshot(self):
            return {"note1234": "# Fixture\n"}
    monkeypatch.setattr(trilium_client, "TriliumClient", Source)
    monkeypatch.setenv("TRILIUM_URL", "http://localhost:4321")
    monkeypatch.setenv("TRILIUM_TOKEN", "dummy")
    monkeypatch.setenv("TRILIUM_STATE_PATH", str(tmp_path / "state.json"))
    monkeypatch.setattr(trilium_sync, "sync_once", lambda source, **kwargs: {
        "added": 1, "updated": 0, "removed": 0, "ingested": not kwargs["dry_run"],
        "details": {"added": ["note1234"], "updated": [], "removed": []}})
    with caplog.at_level(logging.INFO):
        assert trilium_sync.main(["--once", "--dry-run"]) == 0
    assert "note1234" in caplog.text
    assert trilium_sync.main(["--once"]) == 0
    assert list(tmp_path.iterdir()) == []


def test_polling_continues_after_failure_and_stops_during_wait(monkeypatch):
    from app import trilium_client
    class Source:
        def __init__(self, *args, **kwargs):
            pass
    monkeypatch.setattr(trilium_client, "TriliumClient", Source)
    monkeypatch.setenv("TRILIUM_URL", "http://localhost:4321")
    monkeypatch.setenv("TRILIUM_TOKEN", "dummy")
    monkeypatch.setenv("TRILIUM_SYNC_INTERVAL_SECONDS", "1")
    calls = []
    def cycle(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("transient secret")
        return {"added": 0, "updated": 0, "removed": 0, "ingested": False}
    monkeypatch.setattr(trilium_sync, "sync_once", cycle)
    class Event:
        def __init__(self): self.waits = 0
        def is_set(self): return self.waits >= 2
        def wait(self, timeout): self.waits += 1
        def set(self): self.waits = 2
    monkeypatch.setattr(trilium_sync.threading, "Event", Event)
    monkeypatch.setattr(trilium_sync.signal, "signal", lambda *args: None)
    assert trilium_sync.main([]) == 0
    assert len(calls) == 2


def test_cli_http_dry_run_then_once_with_empty_selection(tmp_path):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            assert self.path.startswith("/etapi/notes?")
            assert self.headers.get("Authorization") == "local-test-token"
            data = b'{"results": []}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        def log_message(self, *args):
            pass
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1]),
               "PYTHON_DOTENV_DISABLED": "1", "METRICS_ENABLED": "false",
               "TRILIUM_URL": f"http://127.0.0.1:{server.server_port}",
               "TRILIUM_TOKEN": "local-test-token",
               "TRILIUM_STATE_PATH": str(tmp_path / "runtime/state.json")}
        cmd = [sys.executable, "-m", "app.trilium_sync", "--once"]
        preview = subprocess.run(cmd + ["--dry-run"], cwd=tmp_path, env=env,
                                 capture_output=True, text=True, timeout=20)
        assert preview.returncode == 0, preview.stderr
        assert list(tmp_path.iterdir()) == []
        actual = subprocess.run(cmd, cwd=tmp_path, env=env,
                                capture_output=True, text=True, timeout=20)
        assert actual.returncode == 0, actual.stderr
        manifest = json.loads((tmp_path / "runtime/state.json").read_text())
        assert manifest["managed_ids"] == [] and manifest["pending"] is False
        assert not (tmp_path / "docs").exists() and not (tmp_path / "faiss_index").exists()
    finally:
        server.shutdown()
        thread.join()
        server.server_close()

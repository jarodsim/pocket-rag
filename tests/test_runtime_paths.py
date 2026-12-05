"""Filesystem path configuration must be fixed at process startup."""

import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
PATH_KEYS = ("CACHE_PATH", "CACHE_LOCK_PATH", "LOCK_PATH")


def _paths(overrides: dict[str, str]) -> dict[str, str]:
    env = os.environ.copy()
    for key in PATH_KEYS:
        env.pop(key, None)
    env.update(overrides)
    env["PYTHON_DOTENV_DISABLED"] = "1"
    env["PYTHONPATH"] = str(ROOT)
    result = subprocess.run(
        [sys.executable, "-c", "import json, app.config as c; "
         "print(json.dumps({k: str(getattr(c, k)) for k in "
         "('CACHE_PATH', 'CACHE_LOCK_PATH', 'LOCK_PATH')}))"],
        cwd=ROOT,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(result.stdout)


def test_runtime_paths_preserve_existing_local_defaults():
    assert _paths({}) == {
        "CACHE_PATH": "faiss_cache",
        "CACHE_LOCK_PATH": ".faiss_cache.lock",
        "LOCK_PATH": ".ingest.lock",
    }


def test_runtime_paths_accept_environment_overrides():
    assert _paths({
        "CACHE_PATH": "rag_runtime/faiss_cache",
        "CACHE_LOCK_PATH": "rag_runtime/cache.lock",
        "LOCK_PATH": "rag_runtime/ingest.lock",
    }) == {
        "CACHE_PATH": "rag_runtime/faiss_cache",
        "CACHE_LOCK_PATH": "rag_runtime/cache.lock",
        "LOCK_PATH": "rag_runtime/ingest.lock",
    }

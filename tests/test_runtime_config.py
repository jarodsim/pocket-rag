"""Offline tests for shared runtime_config.json persistence and cross-service reload."""

from __future__ import annotations

import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import types

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load_config_module(monkeypatch):
    """Import app.config even when optional LangChain/dotenv packages are absent."""
    optional_stubs = {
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

    return config_mod


@pytest.fixture
def isolated_config(tmp_path, monkeypatch):
    config_mod = _load_config_module(monkeypatch)
    cfg_path = tmp_path / "rag_runtime" / "runtime_config.json"
    env_path = tmp_path / ".env"
    monkeypatch.setattr(config_mod, "RUNTIME_CONFIG_PATH", cfg_path)
    monkeypatch.setattr(config_mod, "ENV_PATH", env_path)
    config_mod.reset_runtime_config(persist=True, config_path=cfg_path)
    yield config_mod, cfg_path, env_path
    config_mod.reset_runtime_config(persist=False)


def test_update_and_save_persist_overrides_to_runtime_json_not_dotenv(isolated_config):
    config_mod, cfg_path, env_path = isolated_config

    updated = config_mod.update_runtime_config(
        {"CHUNK_SIZE": 1200, "EMBEDDING_MODEL": "nvidia/custom-embed"}
    )
    assert updated["CHUNK_SIZE"] == 1200
    assert updated["EMBEDDING_MODEL"] == "nvidia/custom-embed"
    assert cfg_path.is_file()
    assert not env_path.exists()

    persisted = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert persisted == {
        "CHUNK_SIZE": 1200,
        "EMBEDDING_MODEL": "nvidia/custom-embed",
    }

    saved = config_mod.save_runtime_config()
    assert saved == cfg_path
    assert not env_path.exists()

    # Legacy alias also targets runtime_config.json rather than /app/.env.
    legacy_saved = config_mod.save_runtime_config_to_env()
    assert legacy_saved == cfg_path
    assert not env_path.exists()


def test_external_update_reloads_automatically_and_bumps_generation(isolated_config):
    config_mod, cfg_path, _ = isolated_config
    gen_before = config_mod.get_runtime_config_generation()
    assert config_mod.get_runtime_config()["CHUNK_SIZE"] == config_mod.get_default_config()["CHUNK_SIZE"]

    # Simulate another container writing runtime_config.json atomically.
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cfg_path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(
            {
                "CHUNK_SIZE": 1400,
                "CHUNK_OVERLAP": 150,
                "EMBEDDING_MODEL": "nvidia/new-embed-v2",
                "CHAT_TEMPERATURE": 0.45,
            }
        ),
        encoding="utf-8",
    )
    os.replace(tmp, cfg_path)

    cfg = config_mod.get_runtime_config()
    assert cfg["CHUNK_SIZE"] == 1400
    assert cfg["CHUNK_OVERLAP"] == 150
    assert cfg["EMBEDDING_MODEL"] == "nvidia/new-embed-v2"
    assert cfg["CHAT_TEMPERATURE"] == 0.45
    assert config_mod.get_runtime_config_generation() == gen_before + 1
    assert config_mod.get_chunker_version() == "md-header-v1:1400:150"

    # Second read with unchanged file must be a no-op (generation unchanged).
    assert config_mod.reload_runtime_config_if_changed() is False
    assert config_mod.get_runtime_config_generation() == gen_before + 1


def test_external_reset_restores_defaults(isolated_config):
    config_mod, cfg_path, _ = isolated_config
    config_mod.update_runtime_config({"CHUNK_SIZE": 1100, "RERANK_TOP_N": 9})
    assert config_mod.get_runtime_config()["CHUNK_SIZE"] == 1100
    gen_before = config_mod.get_runtime_config_generation()

    # Simulate another container running reset_runtime_config() (unlinks file).
    cfg_path.unlink()

    cfg = config_mod.get_runtime_config()
    defaults = config_mod.get_default_config()
    assert cfg["CHUNK_SIZE"] == defaults["CHUNK_SIZE"]
    assert cfg["RERANK_TOP_N"] == defaults["RERANK_TOP_N"]
    assert config_mod.get_runtime_config_generation() == gen_before + 1


def test_reset_runtime_config_deletes_shared_file(isolated_config):
    config_mod, cfg_path, _ = isolated_config
    config_mod.update_runtime_config({"CHAT_TEMPERATURE": 0.8})
    assert cfg_path.is_file()

    restored = config_mod.reset_runtime_config()
    assert not cfg_path.exists()
    assert restored == config_mod.get_default_config()


def test_corrupt_runtime_config_file_does_not_crash(isolated_config):
    config_mod, cfg_path, _ = isolated_config
    config_mod.update_runtime_config({"CHUNK_SIZE": 950})
    cfg_path.write_text("{not valid json", encoding="utf-8")

    cfg = config_mod.get_runtime_config()
    assert cfg["CHUNK_SIZE"] == 950


def test_concurrent_partial_updates_preserve_both_keys(isolated_config):
    config_mod, cfg_path, _ = isolated_config
    barrier = threading.Barrier(2)
    errors: list[BaseException] = []

    def writer(updates):
        try:
            barrier.wait(timeout=5)
            config_mod.update_runtime_config(updates)
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    t1 = threading.Thread(target=writer, args=({"CHUNK_SIZE": 1300},))
    t2 = threading.Thread(target=writer, args=({"CHAT_TEMPERATURE": 0.6},))
    t1.start()
    t2.start()
    t1.join(timeout=10)
    t2.join(timeout=10)

    assert not errors
    persisted = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert persisted["CHUNK_SIZE"] == 1300
    assert persisted["CHAT_TEMPERATURE"] == 0.6


def test_cross_process_persistence_and_startup_reload(tmp_path):
    """A new process starting against the same RUNTIME_CONFIG_PATH loads saved overrides."""
    cfg_path = tmp_path / "rag_runtime" / "runtime_config.json"
    stub_preamble = (
        "import importlib.util, sys, types; "
        "stubs = {"
        "'langchain_cloudflare': {'ChatCloudflareWorkersAI': type('C', (), {})}, "
        "'langchain_nvidia_ai_endpoints': {'NVIDIAEmbeddings': type('N', (), {})}, "
        "'dotenv': {'load_dotenv': lambda *a, **kw: False}"
        "}; "
        "[sys.modules.setdefault(n, types.SimpleNamespace(**a)) "
        "for n, a in stubs.items() if importlib.util.find_spec(n) is None]; "
    )

    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT)
    env["RUNTIME_CONFIG_PATH"] = str(cfg_path)

    # Process 1 (e.g. rag-api) updates runtime config.
    subprocess.run(
        [
            sys.executable,
            "-c",
            stub_preamble
            + "import app.config as c; "
            "c.update_runtime_config({'CHUNK_SIZE': 1500, 'EMBEDDING_MODEL': 'nvidia/cross-proc'})",
        ],
        cwd=ROOT,
        env=env,
        check=True,
    )
    assert cfg_path.is_file()

    # Process 2 (e.g. trilium-sync or rebuilt mcp-server) starts fresh and sees it immediately.
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            stub_preamble
            + "import json, app.config as c; "
            "print(json.dumps({'chunk_size': c.CHUNK_SIZE, 'embedding_model': c.EMBEDDING_MODEL, "
            "'chunker': c.get_chunker_version()}))",
        ],
        cwd=ROOT,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    observed = json.loads(result.stdout)
    assert observed == {
        "chunk_size": 1500,
        "embedding_model": "nvidia/cross-proc",
        "chunker": "md-header-v1:1500:100",
    }


def test_models_are_not_hardcoded_and_require_env_configuration(tmp_path):
    """Without model env vars, defaults stay empty and client factories fail fast."""
    cfg_path = tmp_path / "rag_runtime" / "runtime_config.json"
    stub_preamble = (
        "import importlib.util, sys, types; "
        "stubs = {"
        "'langchain_cloudflare': {'ChatCloudflareWorkersAI': type('C', (), {'__init__': lambda self, **kw: self.__dict__.update(kw)})}, "
        "'langchain_nvidia_ai_endpoints': {'NVIDIAEmbeddings': type('N', (), {'__init__': lambda self, **kw: self.__dict__.update(kw)})}, "
        "'dotenv': {'load_dotenv': lambda *a, **kw: False}"
        "}; "
        "[sys.modules.setdefault(n, types.SimpleNamespace(**a)) "
        "for n, a in stubs.items() if importlib.util.find_spec(n) is None]; "
    )

    env = os.environ.copy()
    for key in ("EMBEDDING_MODEL", "CHAT_MODEL", "RERANK_MODEL"):
        env.pop(key, None)
    env["NVIDIA_API_KEY"] = "test-key"
    env["PYTHONPATH"] = str(ROOT)
    env["RUNTIME_CONFIG_PATH"] = str(cfg_path)

    script = (
        stub_preamble
        + "\nimport json, app.config as c\n"
        "errors = {}\n"
        "for name, fn in (('embed', c.get_embeddings), ('llm', c.get_llm)):\n"
        "    try:\n"
        "        fn()\n"
        "    except ValueError as exc:\n"
        "        errors[name] = str(exc)\n"
        "print(json.dumps({"
        "'defaults': {k: c.get_default_config()[k] for k in ('EMBEDDING_MODEL', 'CHAT_MODEL', 'RERANK_MODEL')}, "
        "'reranker_is_none': c.get_reranker() is None, "
        "'errors': errors"
        "}))"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    observed = json.loads(result.stdout)
    assert observed["defaults"] == {
        "EMBEDDING_MODEL": "",
        "CHAT_MODEL": "",
        "RERANK_MODEL": "",
    }
    assert observed["reranker_is_none"] is True
    assert "EMBEDDING_MODEL" in observed["errors"]["embed"]
    assert ".env" in observed["errors"]["embed"]
    assert "CHAT_MODEL" in observed["errors"]["llm"]
    assert ".env" in observed["errors"]["llm"]


def test_models_initialize_from_env_and_flow_to_clients(tmp_path):
    """Initial models come from env/.env and populate defaults and clients."""
    cfg_path = tmp_path / "rag_runtime" / "runtime_config.json"
    stub_preamble = (
        "import importlib.util, sys, types; "
        "stubs = {"
        "'langchain_cloudflare': {'ChatCloudflareWorkersAI': type('C', (), {'__init__': lambda self, **kw: self.__dict__.update(kw)})}, "
        "'langchain_nvidia_ai_endpoints': {'NVIDIAEmbeddings': type('N', (), {'__init__': lambda self, **kw: self.__dict__.update(kw)})}, "
        "'dotenv': {'load_dotenv': lambda *a, **kw: False}"
        "}; "
        "[sys.modules.setdefault(n, types.SimpleNamespace(**a)) "
        "for n, a in stubs.items() if importlib.util.find_spec(n) is None]; "
    )

    env = os.environ.copy()
    env["EMBEDDING_MODEL"] = "nvidia/env-embed-model"
    env["CHAT_MODEL"] = "@cf/env/chat-model"
    env["RERANK_MODEL"] = "nvidia/env-rerank-model"
    env["NVIDIA_API_KEY"] = "test-key"
    env["PYTHONPATH"] = str(ROOT)
    env["RUNTIME_CONFIG_PATH"] = str(cfg_path)

    script = (
        stub_preamble
        + "import json, app.config as c; "
        "emb = c.get_embeddings(); "
        "llm = c.get_llm(); "
        "rr = c.get_reranker(); "
        "print(json.dumps({"
        "'defaults': {k: c.get_default_config()[k] for k in ('EMBEDDING_MODEL', 'CHAT_MODEL', 'RERANK_MODEL')}, "
        "'emb_model': emb.model, "
        "'llm_model': getattr(llm, 'model_name', None) or getattr(llm, 'model', None), "
        "'rerank_model': rr.model if rr is not None else None"
        "}))"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    observed = json.loads(result.stdout)
    assert observed == {
        "defaults": {
            "EMBEDDING_MODEL": "nvidia/env-embed-model",
            "CHAT_MODEL": "@cf/env/chat-model",
            "RERANK_MODEL": "nvidia/env-rerank-model",
        },
        "emb_model": "nvidia/env-embed-model",
        "llm_model": "@cf/env/chat-model",
        "rerank_model": "nvidia/env-rerank-model",
    }


def test_required_config_keys_are_not_hardcoded_and_fail_fast_when_missing(tmp_path):
    """Importing app.config without required .env settings must fail fast."""
    cfg_path = tmp_path / "rag_runtime" / "runtime_config.json"
    stub_preamble = (
        "import importlib.util, sys, types; "
        "stubs = {"
        "'langchain_cloudflare': {'ChatCloudflareWorkersAI': type('C', (), {'__init__': lambda self, **kw: self.__dict__.update(kw)})}, "
        "'langchain_nvidia_ai_endpoints': {'NVIDIAEmbeddings': type('N', (), {'__init__': lambda self, **kw: self.__dict__.update(kw)})}, "
        "'dotenv': {'load_dotenv': lambda *a, **kw: False}"
        "}; "
        "[sys.modules.setdefault(n, types.SimpleNamespace(**a)) "
        "for n, a in stubs.items() if importlib.util.find_spec(n) is None]; "
    )

    env = os.environ.copy()
    removed = ("CHAT_TEMPERATURE", "CHUNK_SIZE", "CACHE_TTL_SECONDS", "METRICS_RETENTION_DAYS")
    for key in removed:
        env.pop(key, None)
    env["PYTHON_DOTENV_DISABLED"] = "1"
    env["PYTHONPATH"] = str(ROOT)
    env["RUNTIME_CONFIG_PATH"] = str(cfg_path)

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            stub_preamble
            + "import json\n"
            "try:\n"
            "    import app.config\n"
            "except ValueError as exc:\n"
            "    print(json.dumps({'error': str(exc)}))\n"
            "else:\n"
            "    raise SystemExit('Expected ValueError when required env vars are missing')\n",
        ],
        cwd=ROOT,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    msg = json.loads(result.stdout)["error"]
    assert ".env" in msg
    for key in removed:
        assert key in msg


def test_all_config_defaults_initialize_from_env(tmp_path):
    """All runtime, cache, chunking, metrics, and rerank URL defaults come from env/.env."""
    cfg_path = tmp_path / "rag_runtime" / "runtime_config.json"
    stub_preamble = (
        "import importlib.util, sys, types; "
        "stubs = {"
        "'langchain_cloudflare': {'ChatCloudflareWorkersAI': type('C', (), {'__init__': lambda self, **kw: self.__dict__.update(kw)})}, "
        "'langchain_nvidia_ai_endpoints': {'NVIDIAEmbeddings': type('N', (), {'__init__': lambda self, **kw: self.__dict__.update(kw)})}, "
        "'dotenv': {'load_dotenv': lambda *a, **kw: False}"
        "}; "
        "[sys.modules.setdefault(n, types.SimpleNamespace(**a)) "
        "for n, a in stubs.items() if importlib.util.find_spec(n) is None]; "
    )

    env = os.environ.copy()
    env.update(
        {
            "PYTHON_DOTENV_DISABLED": "1",
            "PYTHONPATH": str(ROOT),
            "RUNTIME_CONFIG_PATH": str(cfg_path),
            "NVIDIA_API_KEY": "test-key",
            "EMBEDDING_MODEL": "nvidia/custom-embed",
            "CHAT_MODEL": "@cf/custom/chat",
            "RERANK_MODEL": "nvidia/custom-rerank",
            "RERANK_BASE_URL": "https://rerank.example.test/v1/retrieval",
            "CHAT_TEMPERATURE": "0.42",
            "CHAT_MAX_TOKENS": "1024",
            "RAG_LANGUAGE": "en",
            "RAG_PROMPT_TEMPLATE": "Ctx: {context}\nQ: {question}",
            "BM25_STOPWORDS": "en",
            "RERANK_TOP_N": "7",
            "RERANK_SCORE_THRESHOLD": "0.25",
            "HYBRID_SEARCH_K": "14",
            "RRF_K": "45",
            "CHUNK_SIZE": "1200",
            "CHUNK_OVERLAP": "180",
            "CACHE_ENABLED": "false",
            "CACHE_DISTANCE_THRESHOLD": "0.55",
            "CACHE_TTL_SECONDS": "7200",
            "CACHE_CLEANUP_INTERVAL": "45",
            "CACHE_FLUSH_BATCH_SIZE": "25",
            "CACHE_FLUSH_INTERVAL": "15.5",
            "METRICS_ENABLED": "false",
            "METRICS_RETENTION_DAYS": "30",
        }
    )

    script = (
        stub_preamble
        + "import json, app.config as c; "
        "rr = c.get_reranker(); "
        "llm = c.get_llm(); "
        "print(json.dumps({"
        "'defaults': c.get_default_config(), "
        "'llm_max_tokens': getattr(llm, 'max_tokens', None), "
        "'metrics_enabled': c.METRICS_ENABLED, "
        "'metrics_retention_days': c.METRICS_RETENTION_DAYS, "
        "'rerank_url': rr.url if rr is not None else None"
        "}))"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    observed = json.loads(result.stdout)
    assert observed["defaults"] == {
        "CACHE_ENABLED": False,
        "CACHE_DISTANCE_THRESHOLD": 0.55,
        "CACHE_TTL_SECONDS": 7200,
        "CACHE_CLEANUP_INTERVAL": 45,
        "CACHE_FLUSH_BATCH_SIZE": 25,
        "CACHE_FLUSH_INTERVAL": 15.5,
        "RERANK_TOP_N": 7,
        "RERANK_SCORE_THRESHOLD": 0.25,
        "RERANK_MODEL": "nvidia/custom-rerank",
        "HYBRID_SEARCH_K": 14,
        "RRF_K": 45,
        "CHAT_TEMPERATURE": 0.42,
        "CHAT_MAX_TOKENS": 1024,
        "CHAT_MODEL": "@cf/custom/chat",
        "RAG_LANGUAGE": "en",
        "RAG_PROMPT_TEMPLATE": "Ctx: {context}\nQ: {question}",
        "BM25_STOPWORDS": "en",
        "CHUNK_SIZE": 1200,
        "CHUNK_OVERLAP": 180,
        "EMBEDDING_MODEL": "nvidia/custom-embed",
    }
    assert observed["llm_max_tokens"] == 1024
    assert observed["metrics_enabled"] is False
    assert observed["metrics_retention_days"] == 30
    assert observed["rerank_url"] == "https://rerank.example.test/v1/retrieval/nvidia/custom-rerank/reranking"


def test_reranker_requires_rerank_base_url_from_env(tmp_path):
    """When RERANK_MODEL is configured, RERANK_BASE_URL must come from env/.env."""
    cfg_path = tmp_path / "rag_runtime" / "runtime_config.json"
    stub_preamble = (
        "import importlib.util, sys, types; "
        "stubs = {"
        "'langchain_cloudflare': {'ChatCloudflareWorkersAI': type('C', (), {'__init__': lambda self, **kw: self.__dict__.update(kw)})}, "
        "'langchain_nvidia_ai_endpoints': {'NVIDIAEmbeddings': type('N', (), {'__init__': lambda self, **kw: self.__dict__.update(kw)})}, "
        "'dotenv': {'load_dotenv': lambda *a, **kw: False}"
        "}; "
        "[sys.modules.setdefault(n, types.SimpleNamespace(**a)) "
        "for n, a in stubs.items() if importlib.util.find_spec(n) is None]; "
    )

    env = os.environ.copy()
    env.pop("RERANK_BASE_URL", None)
    env["PYTHON_DOTENV_DISABLED"] = "1"
    env["PYTHONPATH"] = str(ROOT)
    env["RUNTIME_CONFIG_PATH"] = str(cfg_path)
    env["NVIDIA_API_KEY"] = "test-key"
    env["RERANK_MODEL"] = "nvidia/custom-rerank"

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            stub_preamble
            + "import json, app.config as c\n"
            "try:\n"
            "    c.get_reranker()\n"
            "except ValueError as exc:\n"
            "    print(json.dumps({'error': str(exc)}))\n"
            "else:\n"
            "    raise SystemExit('Expected ValueError when RERANK_BASE_URL is missing')\n",
        ],
        cwd=ROOT,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    msg = json.loads(result.stdout)["error"]
    assert "RERANK_BASE_URL" in msg
    assert ".env" in msg


def test_web_ui_config_drawer_avoids_flex_clip_and_hardcoded_defaults():
    """Config boxes must not shrink inside the scrolling drawer or hardcode defaults in HTML."""
    html = (ROOT / "app" / "static" / "index.html").read_text(encoding="utf-8")

    section_css = html.split("details.cfg-section {", 1)[1].split("}", 1)[0]
    assert "flex-shrink: 0" in section_css

    drawer_css = html.split(".drawer-content {", 1)[1].split("}", 1)[0]
    assert "overflow-y: auto" in drawer_css
    assert "min-height: 0" in drawer_css

    # No hardcoded "padrão: ..." tags in static HTML; defaults come dynamically from /config.
    assert ">padrão:" not in html

    # CHAT_MAX_TOKENS control is wired in the LLM section and parsed as integer.
    assert 'id="cfg-CHAT_MAX_TOKENS"' in html
    assert 'id="rng-CHAT_MAX_TOKENS"' in html
    assert 'id="def-CHAT_MAX_TOKENS"' in html
    assert '"CHAT_MAX_TOKENS"' in html


def test_chat_max_tokens_defaults_validation_and_llm_propagation(isolated_config, tmp_path):
    config_mod, _, _ = isolated_config

    # Runtime update flows to ChatCloudflareWorkersAI(max_tokens=...).
    updated = config_mod.update_runtime_config({"CHAT_MAX_TOKENS": 1024})
    assert updated["CHAT_MAX_TOKENS"] == 1024
    llm_1024 = config_mod.get_llm()
    assert llm_1024.max_tokens == 1024

    # Explicit override on get_llm takes precedence.
    llm_2048 = config_mod.get_llm(max_tokens=2048)
    assert llm_2048.max_tokens == 2048

    # Validation rejects out-of-range and boolean values.
    for invalid in (0, -1, 32769, True):
        with pytest.raises(ValueError, match="CHAT_MAX_TOKENS"):
            config_mod.validate_and_normalize_config({"CHAT_MAX_TOKENS": invalid})

    # When omitted from env/.env, CHAT_MAX_TOKENS defaults gracefully to 2048.
    cfg_path = tmp_path / "fallback_runtime" / "runtime_config.json"
    stub_preamble = (
        "import importlib.util, sys, types; "
        "stubs = {"
        "'langchain_cloudflare': {'ChatCloudflareWorkersAI': type('C', (), {'__init__': lambda self, **kw: self.__dict__.update(kw)})}, "
        "'langchain_nvidia_ai_endpoints': {'NVIDIAEmbeddings': type('N', (), {'__init__': lambda self, **kw: self.__dict__.update(kw)})}, "
        "'dotenv': {'load_dotenv': lambda *a, **kw: False}"
        "}; "
        "[sys.modules.setdefault(n, types.SimpleNamespace(**a)) "
        "for n, a in stubs.items() if importlib.util.find_spec(n) is None]; "
    )
    env = os.environ.copy()
    env.pop("CHAT_MAX_TOKENS", None)
    env["PYTHON_DOTENV_DISABLED"] = "1"
    env["PYTHONPATH"] = str(ROOT)
    env["RUNTIME_CONFIG_PATH"] = str(cfg_path)
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            stub_preamble
            + "import json, app.config as c; "
            "llm = c.get_llm(); "
            "print(json.dumps({'default': c.get_default_config()['CHAT_MAX_TOKENS'], 'llm_max_tokens': llm.max_tokens}))",
        ],
        cwd=ROOT,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(result.stdout) == {"default": 2048, "llm_max_tokens": 2048}


def test_rag_sync_rebuilds_llm_when_chat_max_tokens_changes(tmp_path):
    """Updating CHAT_MAX_TOKENS at runtime causes app.rag.sync_runtime_components() to rebuild llm."""
    cfg_path = tmp_path / "rag_runtime" / "runtime_config.json"
    stub_preamble = (
        "import importlib, sys, types\n"
        "class _P:\n"
        "    @classmethod\n"
        "    def from_template(cls, t): return cls()\n"
        "    def __or__(self, other): return (self, other)\n"
        "class _O:\n"
        "    def __ror__(self, other): return (other, self)\n"
        "stubs = {\n"
        "    'langchain_community': {},\n"
        "    'langchain_community.vectorstores': {'FAISS': type('FAISS', (), {})},\n"
        "    'langchain_core': {},\n"
        "    'langchain_core.documents': {'Document': type('Document', (), {})},\n"
        "    'langchain_core.prompts': {'ChatPromptTemplate': _P},\n"
        "    'langchain_core.output_parsers': {'StrOutputParser': _O},\n"
        "    'langchain_cloudflare': {'ChatCloudflareWorkersAI': type('C', (), {'__init__': lambda self, **kw: self.__dict__.update(kw)})},\n"
        "    'langchain_nvidia_ai_endpoints': {'NVIDIAEmbeddings': type('N', (), {'__init__': lambda self, **kw: self.__dict__.update(kw)})},\n"
        "    'dotenv': {'load_dotenv': lambda *a, **kw: False},\n"
        "}\n"
        "for n, attrs in stubs.items():\n"
        "    try:\n"
        "        importlib.import_module(n)\n"
        "    except ModuleNotFoundError:\n"
        "        m = types.ModuleType(n)\n"
        "        for k, v in attrs.items(): setattr(m, k, v)\n"
        "        sys.modules[n] = m\n"
    )
    env = os.environ.copy()
    env["CHAT_MAX_TOKENS"] = "2048"
    env["PYTHON_DOTENV_DISABLED"] = "1"
    env["PYTHONPATH"] = str(ROOT)
    env["RUNTIME_CONFIG_PATH"] = str(cfg_path)

    script = (
        stub_preamble
        + "\nimport json, app.config as c, app.rag as r\n"
        "initial = r.llm.max_tokens\n"
        "c.update_runtime_config({'CHAT_MAX_TOKENS': 1024})\n"
        "r.sync_runtime_components()\n"
        "updated = r.llm.max_tokens\n"
        "print(json.dumps({'initial': initial, 'updated': updated}))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(result.stdout) == {"initial": 2048, "updated": 1024}

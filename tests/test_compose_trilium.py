"""Deployment contracts checked without using credentials or a Docker daemon."""

from pathlib import Path
import shutil
import subprocess

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[1]


def _compose():
    return yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))


def _services():
    return _compose()["services"]


def test_default_compose_does_not_require_sync_secret_file(tmp_path):
    if not shutil.which("docker"):
        pytest.skip("Docker CLI unavailable")
    (tmp_path / "docker-compose.yml").write_text(
        (ROOT / "docker-compose.yml").read_text(encoding="utf-8"), encoding="utf-8"
    )
    (tmp_path / ".env").write_text("NVIDIA_API_KEY=\n", encoding="utf-8")
    result = subprocess.run(
        ["docker", "compose", "config", "--quiet"], cwd=tmp_path,
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr


def test_compose_resolves_host_volume_overrides(tmp_path):
    if not shutil.which("docker"):
        pytest.skip("Docker CLI unavailable")
    (tmp_path / "docker-compose.yml").write_text(
        (ROOT / "docker-compose.yml").read_text(encoding="utf-8"), encoding="utf-8"
    )
    (tmp_path / ".env").write_text(
        "NVIDIA_API_KEY=\nDOCS_VOLUME=./docs\n", encoding="utf-8"
    )
    result = subprocess.run(
        ["docker", "compose", "--profile", "mcp", "config", "--quiet"],
        cwd=tmp_path, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr



def test_compose_resolves_in_isolated_project_without_credentials(tmp_path):
    if not shutil.which("docker"):
        pytest.skip("Docker CLI unavailable")
    (tmp_path / "docker-compose.yml").write_text(
        (ROOT / "docker-compose.yml").read_text(encoding="utf-8"), encoding="utf-8"
    )
    (tmp_path / ".env").write_text("NVIDIA_API_KEY=\n", encoding="utf-8")
    (tmp_path / ".env.trilium").write_text(
        "TRILIUM_URL=http://trilium.example.invalid\nTRILIUM_TOKEN=\n", encoding="utf-8"
    )
    result = subprocess.run(
        ["docker", "compose", "--profile", "trilium", "config", "--quiet"],
        cwd=tmp_path, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr


def _env_file_entries(service):
    entries = []
    for item in service.get("env_file", []):
        if isinstance(item, str):
            entries.append((item, True))
        else:
            entries.append((item["path"], item.get("required", True)))
    return entries


def test_secret_example_and_ignore_rules_are_safe():
    trilium_sample = (ROOT / ".env.trilium.example").read_text(encoding="utf-8")
    assert "TRILIUM_TOKEN=" in trilium_sample
    assert trilium_sample.split("TRILIUM_TOKEN=", 1)[1].splitlines()[0].strip() == ""
    for key in ("TRILIUM_URL", "TRILIUM_LABEL", "TRILIUM_SYNC_INTERVAL_SECONDS",
                "TRILIUM_TIMEOUT_SECONDS", "TRILIUM_MAX_NOTES", "TRILIUM_STATE_PATH"):
        assert f"{key}=" in trilium_sample

    mcp_sample = (ROOT / ".env.mcp.example").read_text(encoding="utf-8")
    for key in ("MCP_API_TOKEN", "MCP_READONLY_TOKEN"):
        assert f"{key}=" in mcp_sample
        assert mcp_sample.split(f"{key}=", 1)[1].splitlines()[0].strip() == ""

    api_sample = (ROOT / ".env.api.example").read_text(encoding="utf-8")
    for key in ("API_TOKEN", "API_READONLY_TOKEN"):
        assert f"{key}=" in api_sample
        assert api_sample.split(f"{key}=", 1)[1].splitlines()[0].strip() == ""

    env_example_lines = (ROOT / ".env.example").read_text(encoding="utf-8").splitlines()
    active_env_sample_keys = {
        line.strip().split("=", 1)[0].strip()
        for line in env_example_lines
        if "=" in line and not line.lstrip().startswith("#")
    }
    for env_key in (
        "EMBEDDING_MODEL",
        "CHAT_MODEL",
        "RERANK_MODEL",
        "RERANK_BASE_URL",
        "CHAT_TEMPERATURE",
        "CHAT_MAX_TOKENS",
        "RAG_LANGUAGE",
        "RAG_PROMPT_TEMPLATE",
        "BM25_STOPWORDS",
        "RERANK_TOP_N",
        "RERANK_SCORE_THRESHOLD",
        "HYBRID_SEARCH_K",
        "RRF_K",
        "CHUNK_SIZE",
        "CHUNK_OVERLAP",
        "CACHE_ENABLED",
        "CACHE_DISTANCE_THRESHOLD",
        "CACHE_TTL_SECONDS",
        "CACHE_CLEANUP_INTERVAL",
        "CACHE_FLUSH_BATCH_SIZE",
        "CACHE_FLUSH_INTERVAL",
        "METRICS_ENABLED",
        "METRICS_RETENTION_DAYS",
        "AUDIT_LOG_ENABLED",
        "API_BIND_HOST",
        "MCP_BIND_HOST",
    ):
        assert env_key in active_env_sample_keys

    env_sample_keys = {
        line.lstrip("#").strip().split("=", 1)[0].strip()
        for line in env_example_lines
        if "=" in line
    }
    for isolated_secret in (
        "TRILIUM_TOKEN",
        "MCP_API_TOKEN",
        "MCP_READONLY_TOKEN",
        "API_TOKEN",
        "API_READONLY_TOKEN",
    ):
        assert isolated_secret not in env_sample_keys

    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    dockerignore = (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
    assert {".env.api", ".env.mcp", ".env.trilium", "audit_logs/", "rag_runtime/", ".pytest_cache/"} <= set(gitignore)
    assert {".env", ".env.api", ".env.mcp", ".env.trilium", "docs/", "faiss_index/",
            "metrics/", "audit_logs/", "rag_runtime/"} <= set(dockerignore)


def test_secret_env_files_are_isolated_per_service():
    services = _services()
    assert _env_file_entries(services["rag-api"]) == [
        (".env", True),
        (".env.api", False),
    ]
    assert _env_file_entries(services["trilium-sync"]) == [
        (".env", True),
        (".env.trilium", True),
    ]
    assert _env_file_entries(services["mcp-server"]) == [
        (".env", True),
        (".env.mcp", False),
    ]
    assert "TRILIUM_TOKEN" not in services["rag-api"].get("environment", {})
    assert "TRILIUM_STATE_PATH" not in services["trilium-sync"].get("environment", {})
    for forbidden in ("MCP_API_TOKEN", "MCP_READONLY_TOKEN"):
        assert forbidden not in services["rag-api"].get("environment", {})
        assert forbidden not in services["trilium-sync"].get("environment", {})
    for forbidden in ("API_TOKEN", "API_READONLY_TOKEN"):
        assert forbidden not in services["mcp-server"].get("environment", {})
        assert forbidden not in services["trilium-sync"].get("environment", {})


def test_compose_metrics_path_cannot_diverge_from_shared_mount():
    for name in ("rag-api", "trilium-sync", "mcp-server"):
        assert _services()[name]["environment"]["METRICS_PATH"] == "metrics"
        assert _services()[name]["environment"]["AUDIT_LOG_PATH"] == "audit_logs"


def test_both_services_use_shared_cache_and_lock_paths():
    expected = {
        "CACHE_PATH": "rag_runtime/faiss_cache",
        "CACHE_LOCK_PATH": "rag_runtime/cache.lock",
        "LOCK_PATH": "rag_runtime/ingest.lock",
        "RUNTIME_CONFIG_PATH": "rag_runtime/runtime_config.json",
    }
    for name in ("rag-api", "trilium-sync", "mcp-server"):
        assert all(_services()[name]["environment"][key] == value
                   for key, value in expected.items())


def test_both_services_share_documents_index_metrics_and_cache_parent():
    compose = _compose()
    services = compose["services"]
    expected_volumes = {"rag_docs", "rag_faiss_index", "rag_metrics", "rag_audit_logs", "rag_runtime"}
    assert expected_volumes <= set(compose.get("volumes") or {})
    shared = {
        "${DOCS_VOLUME:-rag_docs}:/app/docs",
        "${FAISS_INDEX_VOLUME:-rag_faiss_index}:/app/faiss_index",
        "${METRICS_VOLUME:-rag_metrics}:/app/metrics",
        "${AUDIT_LOG_VOLUME:-rag_audit_logs}:/app/audit_logs",
        "${RUNTIME_VOLUME:-rag_runtime}:/app/rag_runtime",
    }
    for name in ("rag-api", "trilium-sync", "mcp-server"):
        volumes = set(services[name]["volumes"])
        assert volumes == shared
        assert not any("/app/rag_runtime/faiss_cache" in mount for mount in volumes)
        assert not any("/app/app" in mount for mount in volumes)


def test_sync_is_opt_in_periodic_worker_without_port_or_api_dependency():
    sync = _services()["trilium-sync"]
    assert sync["profiles"] == ["trilium"]
    assert sync["command"] == ["python", "-m", "app.trilium_sync"]
    assert sync["restart"] == "unless-stopped"
    assert "ports" not in sync
    assert "depends_on" not in sync
    assert "profiles" not in _services()["rag-api"]


def test_rag_api_binds_localhost_by_default():
    api = _services()["rag-api"]
    assert api["ports"] == ["${API_BIND_HOST:-127.0.0.1}:5100:5100"]


def test_mcp_server_binds_localhost_by_default():
    mcp = _services()["mcp-server"]
    assert mcp["profiles"] == ["mcp"]
    assert mcp["ports"] == ["${MCP_BIND_HOST:-127.0.0.1}:8000:8000"]


def test_requirements_pin_version_ranges():
    lines = [
        line.strip()
        for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    assert lines
    for spec in lines:
        assert ">=" in spec and "<" in spec, (
            f"Dependency in requirements.txt must specify '>=' and '<' bounds: {spec!r}"
        )


def test_dockerfile_runs_as_non_root_and_defines_healthcheck():
    lines = [
        line.strip()
        for line in (ROOT / "Dockerfile").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    user_lines = [line for line in lines if line.upper().startswith("USER ")]
    assert user_lines, "Dockerfile must switch to a non-root USER"
    final_user = user_lines[-1].split(None, 1)[1].strip()
    assert final_user not in {"root", "0", "0:0"}

    assert any(line.upper().startswith("HEALTHCHECK ") for line in lines), (
        "Dockerfile must define HEALTHCHECK"
    )


def test_compose_services_define_healthchecks():
    services = _services()
    for name in ("rag-api", "trilium-sync", "mcp-server"):
        hc = services[name].get("healthcheck")
        assert isinstance(hc, dict), f"Service {name} is missing healthcheck"
        assert hc.get("test"), f"Service {name} healthcheck must define test"
        assert hc.get("interval")
        assert hc.get("timeout")
        assert hc.get("retries")

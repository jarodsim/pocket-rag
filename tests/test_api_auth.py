"""Offline tests for rag-api optional Bearer auth, RBAC, and route contracts."""

from __future__ import annotations

import ast
import asyncio
import json
from pathlib import Path

import pytest

from app.api_auth import (
    APIBearerAuthMiddleware,
    PUBLIC_ROUTES,
    READONLY_ROUTES,
    load_api_auth_policy,
)

ROOT = Path(__file__).resolve().parents[1]


def _run_asgi(app, scope):
    sent = []

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        sent.append(message)

    asyncio.run(app(scope, receive, send))
    return sent


def test_auth_disabled_by_default_without_tokens():
    policy = load_api_auth_policy({})
    assert policy.enforced is False
    assert policy.admin_token is None
    assert policy.readonly_token is None


def test_require_auth_fails_closed_without_tokens():
    with pytest.raises(ValueError, match="API_REQUIRE_AUTH=true"):
        load_api_auth_policy({"API_REQUIRE_AUTH": "true"})


def test_rejects_identical_admin_and_readonly_tokens():
    with pytest.raises(ValueError, match="must be different"):
        load_api_auth_policy(
            {"API_TOKEN": "same-secret", "API_READONLY_TOKEN": "same-secret"}
        )


@pytest.mark.parametrize("bad_token", [" leading", "trailing ", "line\nbreak", "cr\r"])
def test_rejects_malformed_tokens(bad_token):
    with pytest.raises(ValueError, match="whitespace or line breaks"):
        load_api_auth_policy({"API_TOKEN": bad_token})


def test_two_tier_token_authentication():
    policy = load_api_auth_policy(
        {"API_TOKEN": "admin-secret", "API_READONLY_TOKEN": "reader-secret"}
    )
    assert policy.enforced is True
    assert policy.authenticate("Bearer admin-secret") == "admin"
    assert policy.authenticate("bearer reader-secret") == "readonly"
    assert policy.authenticate("Bearer wrong-secret") is None
    assert policy.authenticate("Basic admin-secret") is None
    assert policy.authenticate("Bearer ") is None
    assert policy.authenticate("Bearer a b") is None
    assert policy.authenticate(None) is None


def test_readonly_only_deployment_is_valid():
    policy = load_api_auth_policy({"API_READONLY_TOKEN": "reader-only"})
    assert policy.enforced is True
    assert policy.authenticate("Bearer reader-only") == "readonly"
    assert policy.authenticate("Bearer anything-else") is None


def test_middleware_passes_all_routes_when_disabled():
    seen = []

    async def inner(scope, receive, send):
        seen.append((scope["method"], scope["path"]))
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    mw = APIBearerAuthMiddleware(inner, load_api_auth_policy({}))
    sent = _run_asgi(mw, {"type": "http", "method": "DELETE", "path": "/documents", "headers": []})
    assert sent[0]["status"] == 200
    assert seen == [("DELETE", "/documents")]


@pytest.mark.parametrize("method,path", sorted(PUBLIC_ROUTES))
def test_middleware_allows_public_routes_without_token(method, path):
    called = False

    async def inner(scope, receive, send):
        nonlocal called
        called = True
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    policy = load_api_auth_policy({"API_TOKEN": "admin-secret"})
    mw = APIBearerAuthMiddleware(inner, policy)
    sent = _run_asgi(mw, {"type": "http", "method": method, "path": path, "headers": []})
    assert called is True
    assert sent[0]["status"] == 200


@pytest.mark.parametrize(
    "method,path",
    [
        ("GET", "/config"),
        ("GET", "/documents"),
        ("GET", "/documents/content"),
        ("GET", "/metrics/summary"),
        ("GET", "/metrics/timeseries"),
        ("POST", "/query"),
        ("PUT", "/config"),
        ("POST", "/config"),
        ("POST", "/config/reset"),
        ("POST", "/config/save-env"),
        ("POST", "/cache/clear"),
        ("POST", "/ingest"),
        ("POST", "/documents/import"),
        ("DELETE", "/documents"),
        ("GET", "/audit"),
        ("GET", "/audit/verify"),
        ("GET", "/openapi.json"),
    ],
)
def test_middleware_rejects_unauthenticated_protected_routes_with_401(method, path):
    called = False

    async def inner(scope, receive, send):
        nonlocal called
        called = True

    policy = load_api_auth_policy({"API_TOKEN": "admin-secret"})
    mw = APIBearerAuthMiddleware(inner, policy)

    for headers in ([], [(b"authorization", b"Bearer wrong")]):
        sent = _run_asgi(
            mw, {"type": "http", "method": method, "path": path, "headers": headers}
        )
        assert not called
        assert sent[0]["status"] == 401
        hdrs = dict(sent[0]["headers"])
        assert hdrs[b"www-authenticate"] == b'Bearer realm="pocket-rag-api"'
        assert hdrs[b"cache-control"] == b"no-store"
        payload = json.loads(sent[1]["body"])
        assert payload["error"] == "unauthorized"
        assert "detail" in payload


@pytest.mark.parametrize("method,path", sorted(READONLY_ROUTES))
def test_middleware_allows_readonly_token_on_readonly_routes(method, path):
    called = False

    async def inner(scope, receive, send):
        nonlocal called
        called = True
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    policy = load_api_auth_policy(
        {"API_TOKEN": "admin-secret", "API_READONLY_TOKEN": "reader-secret"}
    )
    mw = APIBearerAuthMiddleware(inner, policy)
    sent = _run_asgi(
        mw,
        {
            "type": "http",
            "method": method,
            "path": path,
            "headers": [(b"authorization", b"Bearer reader-secret")],
        },
    )
    assert called is True
    assert sent[0]["status"] == 200


@pytest.mark.parametrize(
    "method,path",
    [
        ("PUT", "/config"),
        ("POST", "/config"),
        ("POST", "/config/reset"),
        ("POST", "/config/save-env"),
        ("POST", "/cache/clear"),
        ("POST", "/ingest"),
        ("POST", "/documents/import"),
        ("DELETE", "/documents"),
        ("GET", "/audit"),
        ("GET", "/audit/verify"),
        ("GET", "/docs"),
        ("GET", "/openapi.json"),
        ("POST", "/some-future-admin-endpoint"),
    ],
)
def test_middleware_blocks_readonly_token_on_write_and_unlisted_routes_with_403(
    method, path
):
    called = False

    async def inner(scope, receive, send):
        nonlocal called
        called = True

    policy = load_api_auth_policy(
        {"API_TOKEN": "admin-secret", "API_READONLY_TOKEN": "reader-secret"}
    )
    mw = APIBearerAuthMiddleware(inner, policy)

    sent = _run_asgi(
        mw,
        {
            "type": "http",
            "method": method,
            "path": path,
            "headers": [(b"authorization", b"Bearer reader-secret")],
        },
    )
    assert not called
    assert sent[0]["status"] == 403
    hdrs = dict(sent[0]["headers"])
    assert hdrs[b"cache-control"] == b"no-store"
    payload = json.loads(sent[1]["body"])
    assert payload["error"] == "forbidden"
    assert "API_TOKEN" in payload["detail"]


def test_middleware_allows_admin_token_on_write_routes():
    seen = []

    async def inner(scope, receive, send):
        seen.append((scope["method"], scope["path"]))
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    policy = load_api_auth_policy(
        {"API_TOKEN": "admin-secret", "API_READONLY_TOKEN": "reader-secret"}
    )
    mw = APIBearerAuthMiddleware(inner, policy)

    for method, path in (
        ("DELETE", "/documents"),
        ("POST", "/documents/import"),
        ("PUT", "/config"),
        ("POST", "/config/save-env"),
        ("POST", "/cache/clear"),
    ):
        sent = _run_asgi(
            mw,
            {
                "type": "http",
                "method": method,
                "path": path,
                "headers": [(b"authorization", b"Bearer admin-secret")],
            },
        )
        assert sent[0]["status"] == 200

    assert len(seen) == 5


def test_middleware_passes_lifespan_and_guards_websocket():
    events = []

    async def inner(scope, receive, send):
        events.append(scope["type"])

    policy = load_api_auth_policy(
        {"API_TOKEN": "admin-secret", "API_READONLY_TOKEN": "reader-secret"}
    )
    mw = APIBearerAuthMiddleware(inner, policy)

    _run_asgi(mw, {"type": "lifespan"})
    assert events == ["lifespan"]

    sent_unauth = _run_asgi(mw, {"type": "websocket", "headers": []})
    assert sent_unauth == [{"type": "websocket.close", "code": 4401}]

    sent_ro = _run_asgi(
        mw,
        {"type": "websocket", "headers": [(b"authorization", b"Bearer reader-secret")]},
    )
    assert sent_ro == [{"type": "websocket.close", "code": 4403}]


def test_main_registers_auth_middleware_and_all_mutating_routes_require_admin():
    """Verify app/main.py auth wiring and route RBAC statically without FastAPI installed."""
    source = (ROOT / "app" / "main.py").read_text(encoding="utf-8")
    tree = ast.parse(source)

    middleware_registered = False
    policy_loaded = False
    routes: list[tuple[str, str, str]] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id == "load_api_auth_policy":
                policy_loaded = True
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "app"
            and node.func.attr == "add_middleware"
            and node.args
            and isinstance(node.args[0], ast.Name)
            and node.args[0].id == "APIBearerAuthMiddleware"
        ):
            middleware_registered = True

    for node in tree.body:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for dec in node.decorator_list:
            if (
                isinstance(dec, ast.Call)
                and isinstance(dec.func, ast.Attribute)
                and isinstance(dec.func.value, ast.Name)
                and dec.func.value.id == "app"
                and dec.func.attr in {"get", "post", "put", "delete", "patch"}
                and dec.args
                and isinstance(dec.args[0], ast.Constant)
                and isinstance(dec.args[0].value, str)
            ):
                routes.append((dec.func.attr.upper(), dec.args[0].value, node.name))

    assert policy_loaded, "app/main.py must call load_api_auth_policy()"
    assert middleware_registered, "app/main.py must register APIBearerAuthMiddleware"
    assert len(routes) >= 16

    policy = load_api_auth_policy({"API_TOKEN": "a", "API_READONLY_TOKEN": "r"})
    for method, path, fn_name in routes:
        role = policy.required_role(method, path)
        if (
            method in {"PUT", "DELETE", "PATCH"}
            or (method == "POST" and path != "/query")
            or path in {"/audit", "/audit/verify"}
        ):
            assert role == "admin", (
                f"Sensitive/mutating route {method} {path} ({fn_name}) must require admin, got {role}"
            )
        elif path in {"/", "/dashboard", "/health"}:
            assert role == "public", f"{method} {path} should be public, got {role}"
        else:
            assert role == "readonly", (
                f"Read route {method} {path} ({fn_name}) should be readonly, got {role}"
            )

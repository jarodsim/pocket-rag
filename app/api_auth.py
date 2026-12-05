"""Optional Bearer token authentication and role-based authorization for rag-api."""

from __future__ import annotations

from collections.abc import Mapping
from contextvars import ContextVar
from dataclasses import dataclass
import hmac
import json
import os
from typing import Any

from app.audit_log import record_operation

_TRUTHY = frozenset({"1", "true", "yes", "on"})

_CURRENT_API_ROLE: ContextVar[str | None] = ContextVar("api_role", default=None)
_CURRENT_API_CLIENT: ContextVar[str | None] = ContextVar("api_client", default=None)
_CURRENT_API_USER_AGENT: ContextVar[str | None] = ContextVar(
    "api_user_agent", default=None
)

PUBLIC_ROUTES: frozenset[tuple[str, str]] = frozenset(
    {
        ("GET", "/"),
        ("HEAD", "/"),
        ("GET", "/dashboard"),
        ("HEAD", "/dashboard"),
        ("GET", "/health"),
        ("HEAD", "/health"),
    }
)

READONLY_ROUTES: frozenset[tuple[str, str]] = frozenset(
    {
        ("GET", "/config"),
        ("HEAD", "/config"),
        ("GET", "/documents"),
        ("HEAD", "/documents"),
        ("GET", "/documents/content"),
        ("HEAD", "/documents/content"),
        ("GET", "/metrics/summary"),
        ("HEAD", "/metrics/summary"),
        ("GET", "/metrics/timeseries"),
        ("HEAD", "/metrics/timeseries"),
        ("POST", "/query"),
    }
)


def _parse_token(name: str, raw: str | None) -> str | None:
    if raw is None or raw == "":
        return None
    if "\n" in raw or "\r" in raw or raw != raw.strip():
        raise ValueError(
            f"{name} must not contain leading/trailing whitespace or line breaks"
        )
    return raw


def _is_truthy(raw: str | None) -> bool:
    return bool(raw and raw.strip().lower() in _TRUTHY)


@dataclass(frozen=True)
class APIAuthPolicy:
    enforced: bool
    admin_token: str | None = None
    readonly_token: str | None = None

    def authenticate(self, authorization_header: str | None) -> str | None:
        """Validate an RFC 6750 Bearer Authorization header in constant time."""
        if not authorization_header:
            return None
        parts = authorization_header.strip().split(" ")
        if len(parts) != 2 or parts[0].lower() != "bearer" or not parts[1]:
            return None
        candidate = parts[1]

        matched_admin = (
            self.admin_token is not None
            and hmac.compare_digest(candidate, self.admin_token)
        )
        matched_readonly = (
            self.readonly_token is not None
            and hmac.compare_digest(candidate, self.readonly_token)
        )
        if matched_admin:
            return "admin"
        if matched_readonly:
            return "readonly"
        return None

    @staticmethod
    def required_role(method: str, path: str) -> str:
        """Return 'public', 'readonly', or 'admin' for an HTTP method/path pair.

        Uses an explicit allowlist for public and read-only routes so any
        mutating, destructive, or newly added endpoint defaults to 'admin'.
        """
        key = ((method or "").upper(), path or "")
        if key in PUBLIC_ROUTES:
            return "public"
        if key in READONLY_ROUTES:
            return "readonly"
        return "admin"


def load_api_auth_policy(
    environ: Mapping[str, str] | None = None,
) -> APIAuthPolicy:
    """Build API auth policy from environment variables.

    Auth is enabled automatically when API_TOKEN and/or API_READONLY_TOKEN is set.
    Set API_REQUIRE_AUTH=true to fail closed at startup if no token is configured.
    """
    env = os.environ if environ is None else environ
    admin_token = _parse_token("API_TOKEN", env.get("API_TOKEN"))
    readonly_token = _parse_token("API_READONLY_TOKEN", env.get("API_READONLY_TOKEN"))

    if (
        admin_token is not None
        and readonly_token is not None
        and hmac.compare_digest(admin_token, readonly_token)
    ):
        raise ValueError("API_TOKEN and API_READONLY_TOKEN must be different")

    if admin_token is not None or readonly_token is not None:
        return APIAuthPolicy(
            enforced=True,
            admin_token=admin_token,
            readonly_token=readonly_token,
        )

    if _is_truthy(env.get("API_REQUIRE_AUTH")):
        raise ValueError(
            "API_REQUIRE_AUTH=true requires API_TOKEN or API_READONLY_TOKEN"
        )

    return APIAuthPolicy(enforced=False)


def _extract_header(scope: Mapping[str, Any], name: bytes) -> str | None:
    target = name.lower()
    for raw_key, raw_val in scope.get("headers", ()):
        if raw_key.lower() == target:
            try:
                return raw_val.decode("latin-1")
            except Exception:
                return None
    return None


def _extract_client(scope: Mapping[str, Any]) -> str | None:
    forwarded = _extract_header(scope, b"x-forwarded-for")
    if forwarded:
        first = forwarded.split(",", 1)[0].strip()
        if first:
            return first
    client = scope.get("client")
    if isinstance(client, (tuple, list)) and client and client[0]:
        return str(client[0])
    return None


def get_current_api_actor() -> dict[str, str]:
    """Return sanitized actor metadata for the current rag-api request."""
    actor: dict[str, str] = {
        "role": _CURRENT_API_ROLE.get() or "unauthenticated",
        "transport": "http",
    }
    client = _CURRENT_API_CLIENT.get()
    if client:
        actor["client"] = client
    ua = _CURRENT_API_USER_AGENT.get()
    if ua:
        actor["user_agent"] = ua
    return actor


async def _send_json_error(
    send: Any,
    status: int,
    error: str,
    detail: str,
    *,
    www_authenticate: bool = False,
) -> None:
    body = json.dumps({"error": error, "detail": detail}).encode("utf-8")
    headers = [
        (b"content-type", b"application/json"),
        (b"content-length", str(len(body)).encode("ascii")),
        (b"cache-control", b"no-store"),
    ]
    if www_authenticate:
        headers.append((b"www-authenticate", b'Bearer realm="pocket-rag-api"'))
    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": headers,
        }
    )
    await send({"type": "http.response.body", "body": body})


class APIBearerAuthMiddleware:
    """Native ASGI middleware enforcing optional Bearer auth on rag-api routes."""

    def __init__(self, app: Any, policy: APIAuthPolicy) -> None:
        self.app = app
        self.policy = policy

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        scope_type = scope.get("type")
        if scope_type not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return

        client = _extract_client(scope)
        user_agent = _extract_header(scope, b"user-agent")
        method = (scope.get("method") or "").upper()
        path = scope.get("path") or ""

        if not self.policy.enforced:
            role_token = _CURRENT_API_ROLE.set("unauthenticated")
            client_token = _CURRENT_API_CLIENT.set(client)
            ua_token = _CURRENT_API_USER_AGENT.set(user_agent)
            try:
                await self.app(scope, receive, send)
            finally:
                _CURRENT_API_USER_AGENT.reset(ua_token)
                _CURRENT_API_CLIENT.reset(client_token)
                _CURRENT_API_ROLE.reset(role_token)
            return

        if scope_type == "websocket":
            role = self.policy.authenticate(_extract_header(scope, b"authorization"))
            if role is None:
                record_operation(
                    "api",
                    f"WS {path or '/'}",
                    status="denied",
                    actor={
                        "role": "anonymous",
                        "transport": "websocket",
                        "client": client,
                        "user_agent": user_agent,
                    },
                    details={
                        "ws_close_code": 4401,
                        "reason": "invalid_or_missing_bearer_token",
                    },
                )
                await send({"type": "websocket.close", "code": 4401})
                return
            if role != "admin":
                record_operation(
                    "api",
                    f"WS {path or '/'}",
                    status="denied",
                    actor={
                        "role": role,
                        "transport": "websocket",
                        "client": client,
                        "user_agent": user_agent,
                    },
                    details={
                        "ws_close_code": 4403,
                        "required_role": "admin",
                        "reason": "admin_token_required",
                    },
                )
                await send({"type": "websocket.close", "code": 4403})
                return
            role_token = _CURRENT_API_ROLE.set(role)
            client_token = _CURRENT_API_CLIENT.set(client)
            ua_token = _CURRENT_API_USER_AGENT.set(user_agent)
            try:
                await self.app(scope, receive, send)
            finally:
                _CURRENT_API_USER_AGENT.reset(ua_token)
                _CURRENT_API_CLIENT.reset(client_token)
                _CURRENT_API_ROLE.reset(role_token)
            return

        needed = self.policy.required_role(method, path)
        if needed == "public":
            role_token = _CURRENT_API_ROLE.set("public")
            client_token = _CURRENT_API_CLIENT.set(client)
            ua_token = _CURRENT_API_USER_AGENT.set(user_agent)
            try:
                await self.app(scope, receive, send)
            finally:
                _CURRENT_API_USER_AGENT.reset(ua_token)
                _CURRENT_API_CLIENT.reset(client_token)
                _CURRENT_API_ROLE.reset(role_token)
            return

        role = self.policy.authenticate(_extract_header(scope, b"authorization"))
        if role is None:
            record_operation(
                "api",
                f"{method} {path}".strip(),
                status="denied",
                actor={
                    "role": "anonymous",
                    "transport": "http",
                    "client": client,
                    "user_agent": user_agent,
                },
                details={
                    "http_status": 401,
                    "required_role": needed,
                    "reason": "invalid_or_missing_bearer_token",
                },
            )
            await _send_json_error(
                send,
                401,
                "unauthorized",
                "Valid Bearer token required.",
                www_authenticate=True,
            )
            return

        if needed == "admin" and role != "admin":
            record_operation(
                "api",
                f"{method} {path}".strip(),
                status="denied",
                actor={
                    "role": role,
                    "transport": "http",
                    "client": client,
                    "user_agent": user_agent,
                },
                details={
                    "http_status": 403,
                    "required_role": needed,
                    "reason": "admin_token_required",
                },
            )
            await _send_json_error(
                send,
                403,
                "forbidden",
                "Admin token (API_TOKEN) required for this endpoint.",
            )
            return

        role_token = _CURRENT_API_ROLE.set(role)
        client_token = _CURRENT_API_CLIENT.set(client)
        ua_token = _CURRENT_API_USER_AGENT.set(user_agent)
        try:
            await self.app(scope, receive, send)
        finally:
            _CURRENT_API_USER_AGENT.reset(ua_token)
            _CURRENT_API_CLIENT.reset(client_token)
            _CURRENT_API_ROLE.reset(role_token)

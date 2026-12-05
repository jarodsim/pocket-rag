"""Bearer token authentication and role-based authorization for the MCP server."""

from __future__ import annotations

from collections.abc import Mapping
from contextvars import ContextVar, Token
from dataclasses import dataclass
import hmac
import json
import os
from typing import Any

from app.audit_log import record_operation

_VALID_TRANSPORTS = frozenset({"stdio", "http", "streamable-http", "sse"})
_TRUTHY = frozenset({"1", "true", "yes", "on"})

_CURRENT_MCP_ROLE: ContextVar[str | None] = ContextVar("mcp_role", default=None)
_AUTH_ENFORCED: ContextVar[bool] = ContextVar("mcp_auth_enforced", default=False)
_CURRENT_MCP_TRANSPORT: ContextVar[str | None] = ContextVar(
    "mcp_transport", default=None
)
_CURRENT_MCP_CLIENT: ContextVar[str | None] = ContextVar("mcp_client", default=None)
_CURRENT_MCP_USER_AGENT: ContextVar[str | None] = ContextVar(
    "mcp_user_agent", default=None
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
class MCPAuthPolicy:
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


def load_auth_policy(
    transport: str,
    environ: Mapping[str, str] | None = None,
) -> MCPAuthPolicy:
    """Build a fail-closed authentication policy from environment variables."""
    env = os.environ if environ is None else environ
    norm_transport = (transport or "stdio").strip().lower()
    if norm_transport not in _VALID_TRANSPORTS:
        raise ValueError(
            f"Unsupported MCP_TRANSPORT {transport!r}; use one of: "
            + ", ".join(sorted(_VALID_TRANSPORTS))
        )

    admin_token = _parse_token("MCP_API_TOKEN", env.get("MCP_API_TOKEN"))
    readonly_token = _parse_token("MCP_READONLY_TOKEN", env.get("MCP_READONLY_TOKEN"))

    if (
        admin_token is not None
        and readonly_token is not None
        and hmac.compare_digest(admin_token, readonly_token)
    ):
        raise ValueError("MCP_API_TOKEN and MCP_READONLY_TOKEN must be different")

    if norm_transport == "stdio":
        return MCPAuthPolicy(
            enforced=False,
            admin_token=admin_token,
            readonly_token=readonly_token,
        )

    if admin_token is not None or readonly_token is not None:
        return MCPAuthPolicy(
            enforced=True,
            admin_token=admin_token,
            readonly_token=readonly_token,
        )

    if _is_truthy(env.get("MCP_ALLOW_UNAUTHENTICATED")):
        return MCPAuthPolicy(enforced=False)

    raise ValueError(
        "MCP HTTP transport requires MCP_API_TOKEN or MCP_READONLY_TOKEN "
        "(or set MCP_ALLOW_UNAUTHENTICATED=true explicitly)"
    )


def get_current_role() -> str | None:
    return _CURRENT_MCP_ROLE.get()


def set_current_role(role: str | None) -> Token[str | None]:
    return _CURRENT_MCP_ROLE.set(role)


def reset_current_role(token: Token[str | None]) -> None:
    _CURRENT_MCP_ROLE.reset(token)


def set_auth_enforced(enforced: bool) -> Token[bool]:
    return _AUTH_ENFORCED.set(enforced)


def reset_auth_enforced(token: Token[bool]) -> None:
    _AUTH_ENFORCED.reset(token)


def get_current_actor(default_transport: str = "stdio") -> dict[str, str]:
    """Return sanitized actor metadata for the current MCP invocation."""
    transport = _CURRENT_MCP_TRANSPORT.get() or default_transport
    role = _CURRENT_MCP_ROLE.get()
    if role is None:
        if transport == "stdio":
            role = "stdio"
        else:
            role = "anonymous" if _AUTH_ENFORCED.get() else "unauthenticated"
    actor: dict[str, str] = {"role": role, "transport": transport}
    client = _CURRENT_MCP_CLIENT.get()
    if client:
        actor["client"] = client
    ua = _CURRENT_MCP_USER_AGENT.get()
    if ua:
        actor["user_agent"] = ua
    return actor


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


def require_admin(action: str | None = None) -> None:
    """Block write/admin MCP operations when authenticated with a read-only token."""
    role = _CURRENT_MCP_ROLE.get()
    if role == "readonly" or (_AUTH_ENFORCED.get() and role != "admin"):
        suffix = f" for '{action}'" if action else ""
        raise PermissionError(
            f"Forbidden: admin token (MCP_API_TOKEN) required{suffix}."
        )


def _extract_header(scope: Mapping[str, Any], name: bytes) -> str | None:
    target = name.lower()
    for raw_key, raw_val in scope.get("headers", ()):
        if raw_key.lower() == target:
            try:
                return raw_val.decode("latin-1")
            except Exception:
                return None
    return None


async def _send_unauthorized(send: Any) -> None:
    body = json.dumps(
        {
            "error": "unauthorized",
            "detail": "Valid Bearer token required.",
        }
    ).encode("utf-8")
    await send(
        {
            "type": "http.response.start",
            "status": 401,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode("ascii")),
                (b"www-authenticate", b'Bearer realm="pocket-rag"'),
                (b"cache-control", b"no-store"),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body})


class BearerAuthMiddleware:
    """Native ASGI middleware enforcing Bearer auth without buffering streams."""

    def __init__(
        self,
        app: Any,
        policy: MCPAuthPolicy,
        *,
        transport: str = "http",
    ) -> None:
        self.app = app
        self.policy = policy
        self.transport = transport

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        scope_type = scope.get("type")
        if scope_type not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return

        client = _extract_client(scope)
        user_agent = _extract_header(scope, b"user-agent")
        effective_transport = "websocket" if scope_type == "websocket" else self.transport

        if not self.policy.enforced:
            transport_token = _CURRENT_MCP_TRANSPORT.set(effective_transport)
            client_token = _CURRENT_MCP_CLIENT.set(client)
            ua_token = _CURRENT_MCP_USER_AGENT.set(user_agent)
            try:
                await self.app(scope, receive, send)
            finally:
                _CURRENT_MCP_USER_AGENT.reset(ua_token)
                _CURRENT_MCP_CLIENT.reset(client_token)
                _CURRENT_MCP_TRANSPORT.reset(transport_token)
            return

        auth_header = _extract_header(scope, b"authorization")
        role = self.policy.authenticate(auth_header)
        if role is None:
            record_operation(
                "mcp",
                "auth.bearer",
                status="denied",
                actor={
                    "role": "anonymous",
                    "transport": effective_transport,
                    "client": client,
                    "user_agent": user_agent,
                },
                details={
                    "method": scope.get("method", ""),
                    "path": scope.get("path", ""),
                    "scope_type": scope_type,
                    "http_status": 4401 if scope_type == "websocket" else 401,
                    "reason": "invalid_or_missing_bearer_token",
                },
            )
            if scope_type == "websocket":
                await send({"type": "websocket.close", "code": 4401})
                return
            await _send_unauthorized(send)
            return

        role_token = set_current_role(role)
        enforced_token = set_auth_enforced(True)
        transport_token = _CURRENT_MCP_TRANSPORT.set(effective_transport)
        client_token = _CURRENT_MCP_CLIENT.set(client)
        ua_token = _CURRENT_MCP_USER_AGENT.set(user_agent)
        try:
            await self.app(scope, receive, send)
        finally:
            _CURRENT_MCP_USER_AGENT.reset(ua_token)
            _CURRENT_MCP_CLIENT.reset(client_token)
            _CURRENT_MCP_TRANSPORT.reset(transport_token)
            reset_auth_enforced(enforced_token)
            reset_current_role(role_token)

"""Refuse requests that did not come from NOVA's own interface.

The API has no login: it trusts whoever can reach it, which is meant to be
the person at this computer. A browser breaks that assumption in two ways,
and this middleware closes both.

*DNS rebinding.* A hostile page can point its own domain at ``127.0.0.1``
and then talk to the API "same origin", past CORS. Such a request still
carries the page's domain in ``Host``, so any ``Host`` that is not this
machine or a configured public address is refused (421). Addresses on the
home network (192.168.x.x, 10.x.x.x, ``*.local``...) are refused too unless
``NOVA_ALLOW_LAN=true``: there is no login, so the LAN is opt-in.

*Cross-site requests.* A page cannot read another origin's responses, but a
"simple" POST is sent anyway. A request that changes something and names an
``Origin`` the CORS policy would not allow is refused (403).

Requests with no ``Origin`` (curl, scripts, the MCP server, health checks)
pass: only browsers send it, and only browsers are the threat here.
"""

from __future__ import annotations

import ipaddress
import json
import os
import re
from typing import Any, Awaitable, Callable
from urllib.parse import urlsplit

#: Names the API is reached by inside the Compose network and in tests.
_INTERNAL_HOSTS = {"localhost", "api", "nova-api", "host.docker.internal", "testserver", "test"}

_SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}

#: Largest request body accepted: the document limit plus multipart overhead.
MAX_BODY_BYTES = 55 * 1024 * 1024

_HOST_RE = re.compile(r"^(\[[0-9a-fA-F:.]+\]|[^:]+)(?::\d+)?$")


def _host_of(value: str) -> str:
    """The host of a ``Host`` header or URL authority, lower case, no port."""
    match = _HOST_RE.match(value.strip().lower())
    return match.group(1).strip("[]") if match else ""


def _configured_hosts() -> set[str]:
    hosts: set[str] = set()
    for name in ("NOVA_PUBLIC_URL", "NOVA_CORS_ORIGINS", "NOVA_ALLOWED_HOSTS",
                 "VITE_TUNNEL_HOST", "VITE_ALLOWED_HOSTS"):
        for item in os.getenv(name, "").split(","):
            item = item.strip()
            if not item or item == "*":
                continue
            host = urlsplit(item).hostname if "://" in item else _host_of(item)
            if host:
                hosts.add(host.lower())
    return hosts


def lan_allowed() -> bool:
    """Whether the owner opted in to reaching NOVA from the local network."""
    return os.getenv("NOVA_ALLOW_LAN", "").strip().lower() in {"1", "true", "yes", "on"}


def host_allowed(host: str) -> bool:
    """Whether ``host`` (no port) is this machine, configured, or (opt-in) the LAN."""
    if not host:
        return False
    if host in _INTERNAL_HOSTS or host.endswith(".localhost"):
        return True
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        if host in _configured_hosts():
            return True
        return lan_allowed() and host.endswith(".local")
    if address.is_loopback:
        return True
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
        if address.ipv4_mapped.is_loopback:
            return True
    return lan_allowed() and (address.is_private or address.is_link_local)


def origin_allowed(origin: str, request_host: str) -> bool:
    """Whether a browser page at ``origin`` may change things here."""
    parts = urlsplit(origin)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        return False  # "null", file:, extensions
    host = parts.hostname.lower()
    # The page was served from the address it is calling (the nginx image).
    return host_allowed(host) or host == request_host


class OriginGuardMiddleware:
    """Pure ASGI, so it costs nothing on streaming responses."""

    def __init__(self, app: Callable[..., Awaitable[None]]) -> None:
        self.app = app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope["headers"]}
        host = _host_of(headers.get("host", ""))
        if not host_allowed(host):
            await _refuse(send, 421, "This address is not one NOVA answers to.")
            return

        method = scope["method"].upper()
        origin = headers.get("origin")
        if method not in _SAFE_METHODS and origin is not None and not origin_allowed(origin, host):
            await _refuse(send, 403, "Requests from this site are not allowed.")
            return

        length = headers.get("content-length", "")
        if length.isdigit() and int(length) > MAX_BODY_BYTES:
            await _refuse(send, 413, "The request is too large.")
            return

        await self.app(scope, receive, send)


async def _refuse(send: Any, status: int, detail: str) -> None:
    body = json.dumps({"detail": detail}).encode()
    await send({
        "type": "http.response.start",
        "status": status,
        "headers": [(b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode())],
    })
    await send({"type": "http.response.body", "body": body})

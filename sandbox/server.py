"""HTTP front for the code runner, run inside the ``sandbox`` container.

One endpoint, ``POST /run`` with ``{"code": str, "timeout": int}``, answered
with the fields of :class:`runner.RunResult`; ``GET /health`` for compose.

The container is what isolates: it sits on an internal-only network (the API
can reach it, nothing can reach the internet from it), runs as an unprivileged
user on a read-only filesystem with every capability dropped, and sees the
user's workspace read-only at ``/workspace``. This server adds only the
concurrency cap and the request size limit.
"""

from __future__ import annotations

import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from runner import run_code

MAX_BODY = 256 * 1024
MAX_TIMEOUT = int(os.getenv("SANDBOX_MAX_TIMEOUT", "120"))
_slots = threading.BoundedSemaphore(int(os.getenv("SANDBOX_CONCURRENCY", "2")))


class Handler(BaseHTTPRequestHandler):
    server_version = "nova-sandbox"

    def _send(self, status: int, body: dict) -> None:
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:  # noqa: N802 - http.server naming
        if self.path == "/health":
            self._send(200, {"status": "ok"})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/run":
            self._send(404, {"error": "not found"})
            return
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0 or length > MAX_BODY:
            self._send(413, {"error": f"body must be 1..{MAX_BODY} bytes"})
            return
        try:
            req = json.loads(self.rfile.read(length))
            code = req["code"]
            timeout = max(1, min(int(req.get("timeout", 30)), MAX_TIMEOUT))
            if not isinstance(code, str):
                raise TypeError("code must be a string")
        except (ValueError, KeyError, TypeError) as exc:
            self._send(400, {"error": f"bad request: {exc}"})
            return

        if not _slots.acquire(timeout=timeout):
            self._send(429, {"error": "sandbox busy"})
            return
        try:
            result = run_code(
                code,
                timeout=timeout,
                limits={"cpu_seconds": timeout, "processes": 64},
                extra_env={"NOVA_WORKSPACE": "/workspace"},
            )
        finally:
            _slots.release()
        self._send(200, result.to_dict())

    def log_message(self, fmt: str, *args) -> None:
        # One line per request, without the code itself.
        print(f"sandbox {self.address_string()} {fmt % args}", flush=True)


def main() -> None:
    port = int(os.getenv("SANDBOX_PORT", "8080"))
    ThreadingHTTPServer(("0.0.0.0", port), Handler).serve_forever()


if __name__ == "__main__":
    main()

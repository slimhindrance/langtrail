# Copyright 2026 Chris Lindeman
# SPDX-License-Identifier: Apache-2.0

"""``langtrail serve``: a read-only viewer on 127.0.0.1 using the standard library HTTP server.

This module imports ``http.server`` and is only imported by the ``serve``
command, never by ``import langtrail``.
"""

from __future__ import annotations

import logging
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional
from langtrail.store import Store
from langtrail.viewer import app, render

logger = logging.getLogger(__name__)

HOST = "127.0.0.1"


def without_query(request_line: str) -> str:
    """``GET /a?q=x HTTP/1.1`` as ``GET /a HTTP/1.1``; anything that is not a request line as ``-``."""
    words = request_line.split()
    if len(words) not in (2, 3):
        return "-"
    words[1] = words[1].split("?", 1)[0].split("#", 1)[0]
    return " ".join(words)


def make_handler(store: Store) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = "langtrail"
        sys_version = ""

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002 - stdlib signature
            logger.debug("%s - %s", self.address_string(), format % args)

        def log_request(self, code: object = "-", size: object = "-") -> None:
            # Without the query string: that is where search text travels, and
            # what somebody searched the records for does not belong in a log.
            if isinstance(code, HTTPStatus):
                code = code.value
            self.log_message('"%s" %s %s', without_query(self.requestline), str(code), str(size))

        def log_error(self, format: str, *args: object) -> None:  # noqa: A002 - stdlib signature
            # The standard library quotes the offending request line in these; the status is enough.
            if format == "code %d, message %s" and args:
                self.log_message("code %d", args[0])
                return
            self.log_message(format, *args)

        def _send(self, status: int, body: str, *, content_type: str = "text/html; charset=utf-8", extra: Optional[dict] = None) -> None:
            data = body.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            for name, value in app.SECURITY_HEADERS:
                self.send_header(name, value)
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(data)

        def do_HEAD(self) -> None:  # noqa: N802 - stdlib naming
            self.do_GET()

        def host_allowed(self) -> bool:
            # Reject other Host headers so a web page cannot read records via DNS rebinding.
            port = self.server.server_address[1]
            return self.headers.get("Host", "") in {f"127.0.0.1:{port}", f"localhost:{port}"}

        def do_GET(self) -> None:  # noqa: N802 - stdlib naming
            if not self.host_allowed():
                self._send(HTTPStatus.FORBIDDEN, "forbidden host", content_type="text/plain; charset=utf-8")
                return
            try:
                status, body, extra = self.route()
            except Exception:
                logger.exception("viewer error")
                status, body, extra = HTTPStatus.INTERNAL_SERVER_ERROR, render.page_not_found("Internal error; see the terminal."), None
            self._send(status, body, extra=extra)

        def route(self) -> tuple[int, str, Optional[dict]]:
            return app.route(store, self.path)

    return Handler


def make_server(store: Store, port: int = 8765) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((HOST, port), make_handler(store))
    server.daemon_threads = True
    return server


def serve(db_path: str, port: int = 8765) -> None:
    store = Store(db_path)
    server = make_server(store, port)
    actual = server.server_address[1]
    print(f"langtrail viewer on http://{HOST}:{actual}/  (database: {store.path})  Ctrl+C to stop")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()

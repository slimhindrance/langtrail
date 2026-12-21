# Copyright 2026 Chris Lindeman
# SPDX-License-Identifier: Apache-2.0

"""``langtrail collect``: one shared record for several hosts.

The collector is the viewer plus one write endpoint. Ledgers that were given
its address (``LANGTRAIL_ENDPOINT``) send it copies of their records, it stores
them in its own SQLite file, and anyone allowed to connect reads them in the
same pages ``langtrail serve`` shows.

It is opt-in on both sides. ``langtrail serve`` and a ledger without an
endpoint behave exactly as before, and this module is imported only by the
``collect`` command.

Who may connect:

- On a loopback address it accepts plain HTTP, for trying it out on one machine.
- On any other address it requires TLS, and it requires every client to
  present a certificate issued by the CA you name (``--client-ca``). That one
  check covers the applications that send records and the browsers that read
  them. ``--allow-cn`` narrows it to named certificates and ``--client-crl``
  honours revocations.
- ``--allow-anonymous`` turns the client-certificate requirement off. It has to
  be asked for by name, because then anyone who can reach the port can read
  and add records.

Everyone the collector admits can both read and write: there are no roles yet.
"""

from __future__ import annotations

import json
import logging
import os
import socket
import ssl
import sys
from http import HTTPStatus
from http.server import ThreadingHTTPServer
from typing import Any, Iterable, Optional, Union
from urllib.parse import urlsplit

from langtrail import _net, wire
from langtrail._version import __version__
from langtrail.store import Store, now_iso
from langtrail.viewer import server as viewer_server

logger = logging.getLogger(__name__)

DEFAULT_PORT = 8765
DEFAULT_MAX_BODY = 32 * 1024 * 1024
HANDSHAKE_TIMEOUT = 10.0  # seconds a client gets to complete the TLS handshake
REQUEST_TIMEOUT = 60.0  # seconds a connection may sit idle or stall mid-request
_DISCARD_LIMIT = 256 * 1024 * 1024  # how much of a refused request body is read off the wire before answering

_CONTROL_CHARS = {c: f"\\x{c:02x}" for c in (*range(0x20), *range(0x7F, 0xA0))}


# -------------------------------------------------------------------- ingest
def _stamp_source(row: dict, source: dict) -> None:
    """Record where a run came from, under ``extra.source``, so runs from different hosts can be told apart."""
    text = row.get("extra")
    if text is None:
        return
    extra = json.loads(text)  # wire.decode_op already checked it is a JSON object
    extra["source"] = source
    row["extra"] = json.dumps(extra, separators=(",", ":"))


def ingest(store: Store, raw_ops: list, source: dict) -> dict:
    """Check and store one request's operations. Returns what the client is told."""
    rejected: list[dict] = []
    batch: list[tuple[int, str, Any]] = []
    for index, raw in enumerate(raw_ops):
        try:
            kind, payload = wire.decode_op(raw)
        except wire.WireError as exc:
            rejected.append({"index": index, "error": str(exc)})
            continue
        if kind == "feedback":
            row = payload["row"]
            if payload["project"] is not None:
                # Project ids are local to each database; look ours up by name.
                with store.transaction() as conn:
                    row["project_id"] = store.project_id_for(conn, payload["project"])
            batch.append((index, kind, row))
        else:
            _stamp_source(payload["row"], source)
            batch.append((index, kind, payload))
    if batch:
        try:
            store.write_batch([(kind, payload) for _, kind, payload in batch])
        except Exception:
            logger.warning("a batch could not be stored as a whole; storing its records one by one", exc_info=True)
            for index, kind, payload in batch:
                try:
                    store.write_batch([(kind, payload)])
                except Exception as exc:
                    logger.warning("a record could not be stored: %s", type(exc).__name__)
                    rejected.append({"index": index, "error": "the collector could not store this record"})
    rejected.sort(key=lambda item: item["index"])
    return {"accepted": len(raw_ops) - len(rejected), "rejected": rejected}


# -------------------------------------------------------------------- server
class CollectorServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(
        self, address: tuple[str, int], handler: type, *, store: Store, ssl_context: Optional[ssl.SSLContext] = None
    ) -> None:
        self.address_family = socket.AF_INET6 if ":" in address[0] else socket.AF_INET
        self.store = store
        self.ssl_context = ssl_context
        super().__init__(address, handler)

    def get_request(self) -> tuple[Any, Any]:
        sock, addr = super().get_request()
        if self.ssl_context is not None:
            # The handshake itself runs in the request's own thread (Handler.setup),
            # so a slow or silent client cannot hold up everyone else.
            sock = self.ssl_context.wrap_socket(sock, server_side=True, do_handshake_on_connect=False)
        return sock, addr

    def handle_error(self, request: Any, client_address: Any) -> None:
        exc = sys.exc_info()[1]
        peer = client_address[0] if client_address else "?"
        if isinstance(exc, OSError):  # includes TLS failures, timeouts and dropped connections
            logger.info("%s connection ended: %s", peer, exc)
        else:
            logger.exception("%s error while handling a request", peer)


def make_handler(
    store: Store, *, allow_cns: Optional[frozenset[str]], max_body: int, tls: bool
) -> type:
    base = viewer_server.make_handler(store)

    class Handler(base):  # type: ignore[misc, valid-type]
        protocol_version = "HTTP/1.1"
        timeout = REQUEST_TIMEOUT
        peer_names: list[str] = []

        # ----------------------------------------------------- connection
        def setup(self) -> None:
            if isinstance(self.request, ssl.SSLSocket):
                self.request.settimeout(HANDSHAKE_TIMEOUT)
                self.request.do_handshake()
            super().setup()
            self.peer_names = _net.peer_common_names(self.request)

        def finish(self) -> None:
            try:
                super().finish()
            finally:
                store.close()  # this thread's database connection

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002 - stdlib signature
            line = (format % args).translate(_CONTROL_CHARS)
            logger.info("%s %s %s", self.client_address[0], self.client_name or "-", line)

        def log_error(self, format: str, *args: object) -> None:  # noqa: A002 - stdlib signature
            if format.startswith("Request timed out"):  # an idle kept-alive connection reaching its limit
                logger.debug("%s idle connection closed", self.client_address[0])
                return
            self.log_message(format, *args)

        @property
        def client_name(self) -> Optional[str]:
            return self.peer_names[0] if self.peer_names else None

        # -------------------------------------------------- who may connect
        def host_allowed(self) -> bool:
            if tls:
                # A page on another site cannot reach us under its own name:
                # our certificate would not match and the browser would stop.
                return True
            port = self.server.server_address[1]
            return self.headers.get("Host", "") in {f"127.0.0.1:{port}", f"localhost:{port}", f"[::1]:{port}"}

        def authorized(self) -> bool:
            if allow_cns is None:
                return True
            return any(name in allow_cns for name in self.peer_names)

        def _json(self, status: int, payload: dict) -> None:
            self._send(status, json.dumps(payload), content_type="application/json")

        # ----------------------------------------------------------- reads
        def do_GET(self) -> None:  # noqa: N802 - stdlib naming
            if self.host_allowed() and not self.authorized():
                self._json(HTTPStatus.FORBIDDEN, {"error": "this client certificate is not on the collector's allow list"})
                return
            if self.host_allowed() and urlsplit(self.path).path == wire.HEALTH_PATH:
                self._json(
                    HTTPStatus.OK,
                    {
                        "service": "langtrail-collector",
                        "version": __version__,
                        "format": wire.WIRE_VERSION,
                        "max_body": max_body,
                        "client": self.client_name,
                    },
                )
                return
            super().do_GET()

        # ---------------------------------------------------------- writes
        def _discard_body(self) -> None:
            """Read a request body we are about to refuse off the wire.

            Answering before the client has finished sending would reset the
            connection, and the client would see a network error where it
            should see our reason.
            """
            try:
                length = int(self.headers.get("Content-Length", ""))
            except ValueError:
                length = -1
            if self.headers.get("Transfer-Encoding") or not 0 <= length <= _DISCARD_LIMIT:
                self.close_connection = True
                return
            while length > 0:
                chunk = self.rfile.read(min(length, 65536))
                if not chunk:
                    self.close_connection = True
                    return
                length -= len(chunk)

        def _refuse(self, status: int, reason: str) -> None:
            self._discard_body()
            self._json(status, {"error": reason})

        def do_POST(self) -> None:  # noqa: N802 - stdlib naming
            if not self.host_allowed():
                return self._refuse(HTTPStatus.FORBIDDEN, "forbidden host")
            if not self.authorized():
                return self._refuse(HTTPStatus.FORBIDDEN, "this client certificate is not on the collector's allow list")
            if urlsplit(self.path).path != wire.BATCH_PATH:
                return self._refuse(HTTPStatus.NOT_FOUND, "not found")
            if self.headers.get("Origin") is not None:
                # Browsers add Origin to cross-site writes; ledgers never send it.
                return self._refuse(HTTPStatus.FORBIDDEN, "requests from web pages are not accepted")
            if self.headers.get_content_type() != "application/json":
                return self._refuse(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "Content-Type must be application/json")
            if self.headers.get("Transfer-Encoding"):
                return self._refuse(HTTPStatus.LENGTH_REQUIRED, "send a Content-Length, not a chunked body")
            try:
                length = int(self.headers.get("Content-Length", ""))
            except ValueError:
                length = -1
            if length < 0:
                return self._refuse(HTTPStatus.LENGTH_REQUIRED, "Content-Length is required")
            if length > max_body:
                return self._refuse(
                    HTTPStatus.REQUEST_ENTITY_TOO_LARGE, f"the request is larger than this collector accepts ({max_body} bytes)"
                )
            body = self.rfile.read(length)
            if len(body) != length:
                self.close_connection = True
                return self._json(HTTPStatus.BAD_REQUEST, {"error": "the request body ended early"})
            try:
                client, raw_ops = wire.decode_body(json.loads(body))
            except wire.WireError as exc:
                return self._json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except (ValueError, RecursionError):
                return self._json(HTTPStatus.BAD_REQUEST, {"error": "the request body is not valid JSON"})
            source = {"received_at": now_iso(), "address": self.client_address[0]}
            if client.get("host"):
                source["host"] = client["host"]  # what the sender calls itself; not verified
            if self.client_name:
                source["certificate"] = self.client_name  # verified during the TLS handshake
            try:
                result = ingest(store, raw_ops, source)
            except Exception:
                logger.exception("could not store a request")
                return self._json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "the collector could not store the request"})
            self._json(HTTPStatus.OK, result)

    return Handler


def make_collector(
    store: Union[Store, str, "os.PathLike[str]"],
    *,
    host: str = "127.0.0.1",
    port: int = DEFAULT_PORT,
    tls_cert: Optional[str] = None,
    tls_key: Optional[str] = None,
    client_ca: Optional[str] = None,
    client_crl: Optional[str] = None,
    allow_cns: Optional[Iterable[str]] = None,
    allow_anonymous: bool = False,
    max_body: int = DEFAULT_MAX_BODY,
) -> CollectorServer:
    """Build the server, refusing any combination of settings that would expose records by accident.

    ``store`` may be a database path; the file is then opened only once the settings have passed.
    """
    names = frozenset(allow_cns) if allow_cns else None
    if tls_key and not tls_cert:
        raise ValueError("--tls-key needs --tls-cert")
    if client_ca and not tls_cert:
        raise ValueError("--client-ca needs --tls-cert and --tls-key: client certificates are checked during the TLS handshake")
    if client_crl and not client_ca:
        raise ValueError("--client-crl needs --client-ca")
    if names and not client_ca:
        raise ValueError("--allow-cn needs --client-ca: a certificate name means nothing unless the certificate was verified")
    if client_ca and allow_anonymous:
        raise ValueError("--allow-anonymous and --client-ca contradict each other; pass one of them")
    if not _net.is_loopback(host):
        if not tls_cert:
            raise ValueError(
                f"refusing to listen on {host or 'all addresses'} without TLS: pass --tls-cert and --tls-key "
                "(plain HTTP is accepted only on a loopback address such as 127.0.0.1)"
            )
        if not client_ca and not allow_anonymous:
            raise ValueError(
                f"refusing to listen on {host or 'all addresses'} without client certificates: anyone who can reach "
                "this address could read and add records. Pass --client-ca, or --allow-anonymous to accept that."
            )
    if max_body <= 0:
        raise ValueError("the request size limit must be positive")
    for label, path in (("--tls-cert", tls_cert), ("--tls-key", tls_key), ("--client-ca", client_ca), ("--client-crl", client_crl)):
        if path and not os.path.isfile(path):
            raise ValueError(f"{label}: file not found: {path}")
    context = None
    if tls_cert:
        try:
            context = _net.server_context(tls_cert, tls_key, client_ca, client_crl)
        except (OSError, ValueError) as exc:  # ssl.SSLError is an OSError
            raise ValueError(f"cannot load the TLS files: {exc}") from exc
    if not isinstance(store, Store):
        store = Store(store)
    handler = make_handler(store, allow_cns=names, max_body=int(max_body), tls=context is not None)
    return CollectorServer((host, port), handler, store=store, ssl_context=context)


def describe(server: CollectorServer, *, client_ca: Optional[str], allow_cns: Optional[Iterable[str]]) -> str:
    """The lines ``langtrail collect`` prints when it starts, so the operator sees what was opened to whom."""
    store = server.store
    host, port = server.server_address[0], server.server_address[1]
    shown = f"[{host}]" if ":" in str(host) else host
    scheme = "https" if server.ssl_context is not None else "http"
    if server.ssl_context is None:
        access = "this machine only (loopback, no TLS)"
    elif client_ca:
        names = sorted(allow_cns or ())
        access = "clients with a certificate from " + client_ca
        if names:
            access += ", limited to: " + ", ".join(names)
    else:
        access = "ANYONE who can reach this address (--allow-anonymous)"
    return (
        f"langtrail collector on {scheme}://{shown}:{port}/  (database: {store.path})\n"
        f"  who can read and add records: {access}\n"
        f"  ledgers send to it with LANGTRAIL_ENDPOINT={scheme}://<this host>:{port}\n"
        "  Ctrl+C to stop"
    )


def collect(db_path: str, **options: Any) -> None:
    server = make_collector(db_path, **options)
    print(describe(server, client_ca=options.get("client_ca"), allow_cns=options.get("allow_cns")), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()

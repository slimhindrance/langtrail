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

Without ``--access`` everyone the collector admits can read and write
everything. With ``--access FILE`` each certificate gets only what the policy
file grants it (see ``langtrail.access``), and every request is entered in a
hash-chained audit log (see ``langtrail.audit``).
"""

from __future__ import annotations

import json
import logging
import os
import signal
import socket
import ssl
import sys
import threading
import time
from http import HTTPStatus
from http.server import ThreadingHTTPServer
from typing import Any, Iterable, Optional, Union
from urllib.parse import parse_qs, unquote, urlsplit

from langtrail import _net, access, audit, wire
from langtrail._version import __version__
from langtrail.store import Store, now_iso
from langtrail.viewer import render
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


class _Tally:
    """What one request did, for its audit entry. Counts only; never content."""

    def __init__(self) -> None:
        self.stored: dict[str, dict[str, int]] = {}
        self.denied: dict[str, int] = {}
        self.dropped = 0
        self.refusals: list[dict] = []

    def store(self, project: Optional[str], kind: str) -> None:
        kinds = self.stored.setdefault(project or "", {})
        kinds[kind] = kinds.get(kind, 0) + 1

    def deny(self, index: int, project: Optional[str], reason: str) -> None:
        self.denied[project or ""] = self.denied.get(project or "", 0) + 1
        self.refusals.append({"index": index, "error": "not allowed: " + reason})

    def fail(self, index: int) -> None:
        self.refusals.append({"index": index, "error": "the collector could not store this record"})

    def outcome(self, invalid: int) -> str:
        if self.denied:
            return "partial" if self.stored else "denied"
        if not self.stored and not self.dropped and (invalid or self.refusals):
            return "refused"  # nothing in the request could be stored
        return "allowed"

    def detail(self, invalid: int, host: Optional[str]) -> dict:
        failed = sum(1 for item in self.refusals if not item["error"].startswith("not allowed"))
        fields = {"stored": self.stored, "denied": self.denied, "dropped": self.dropped, "invalid": invalid,
                  "failed": failed, "host": host}
        return {key: value for key, value in fields.items() if value}


def ingest_guarded(
    store: Store, raw_ops: list, source: dict, guard: access.WriteGuard, *, actor: Optional[str], address: str
) -> dict:
    """``ingest`` for a collector with an access policy.

    Each record is checked against what the sender may write just before it is
    stored, on the same connection. The request's audit entry is committed in
    the same transaction as its records, so either both are in the database or
    neither is: if the entry cannot be written, nothing is stored.
    """
    rejected: list[dict] = []
    decoded: list[tuple[int, str, dict]] = []
    for index, raw in enumerate(raw_ops):
        try:
            kind, payload = wire.decode_op(raw)
        except wire.WireError as exc:
            rejected.append({"index": index, "error": str(exc)})
            continue
        if kind != "feedback":
            _stamp_source(payload["row"], source)
        decoded.append((index, kind, payload))
    invalid = len(rejected)

    tally = _Tally()
    with store.transaction() as conn:
        for index, kind, payload in decoded:
            # Each record gets a savepoint, so one that cannot be stored is undone alone.
            conn.execute("SAVEPOINT record")
            try:
                decision = guard.check(conn, kind, payload)
                if not decision.allowed:
                    tally.deny(index, decision.project, decision.reason or "")
                    continue
                if kind == "feedback":
                    row = payload["row"]
                    if payload["project"] is not None:
                        row["project_id"] = store.project_id_for(conn, payload["project"])
                    stored = store.apply(conn, kind, row)
                else:
                    stored = store.apply(conn, kind, payload)
                if stored:
                    tally.store(decision.project, kind)
                else:
                    tally.dropped += 1  # an update for a run the collector never received
            except Exception as exc:
                logger.warning("a record could not be stored: %s", type(exc).__name__)
                conn.execute("ROLLBACK TO record")
                tally.fail(index)
            finally:
                conn.execute("RELEASE record")
        audit.append(
            conn,
            action="write.batch",
            actor=actor,
            address=address,
            outcome=tally.outcome(invalid),
            detail=tally.detail(invalid, source.get("host")),
        )
    rejected.extend(tally.refusals)
    rejected.sort(key=lambda item: item["index"])
    return {"accepted": len(raw_ops) - len(rejected), "rejected": rejected}


# -------------------------------------------------------------------- server
class CollectorServer(ThreadingHTTPServer):
    daemon_threads = True
    REFUSED_EVERY = 10.0  # seconds between audit entries for refused connections from one address

    def __init__(
        self, address: tuple[str, int], handler: type, *, store: Store, ssl_context: Optional[ssl.SSLContext] = None
    ) -> None:
        self.address_family = socket.AF_INET6 if ":" in address[0] else socket.AF_INET
        self.store = store
        self.ssl_context = ssl_context
        self.policy_file: Optional[access.PolicyFile] = None  # set by make_collector when --access is given
        self._refused: dict[str, list] = {}
        self._refused_lock = threading.Lock()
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
            if self.policy_file is not None and isinstance(exc, ssl.SSLError):
                self._audit_refused(peer, exc)
        else:
            logger.exception("%s error while handling a request", peer)

    def _audit_refused(self, peer: str, exc: ssl.SSLError) -> None:
        """Enter a failed TLS handshake in the audit log: no certificate, an untrusted one, a revoked one.

        Whoever is on the other end has not proved who they are, so they must
        not be able to fill the log: one entry per address every
        ``REFUSED_EVERY`` seconds, carrying a count of the ones in between.
        """
        now = time.monotonic()
        with self._refused_lock:
            if len(self._refused) > 4096:
                self._refused.clear()
            state = self._refused.setdefault(peer, [float("-inf"), 0])
            if now - state[0] < self.REFUSED_EVERY:
                state[1] += 1
                return
            repeats, state[0], state[1] = state[1], now, 0
        reason = getattr(exc, "verify_message", None) or getattr(exc, "reason", None) or str(exc)
        detail: dict[str, Any] = {"reason": str(reason)[:200]}
        if repeats:
            detail["earlier_attempts_not_listed"] = repeats
        try:
            audit.record(self.store, action="tls.refused", address=peer, outcome="refused", detail=detail)
        except Exception:
            logger.exception("could not enter a refused connection in the audit log")
        finally:
            self.store.close()  # this thread's database connection


_NO_ENTRY = "this client certificate has no entry in the collector's access policy"


def make_handler(
    store: Store,
    *,
    allow_cns: Optional[frozenset[str]],
    max_body: int,
    tls: bool,
    policy_file: Optional[access.PolicyFile] = None,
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
            super().log_error(format, *args)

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

        def _audit(self, action: str, **fields: Any) -> None:
            if fields.get("target") is not None:
                fields["target"] = str(fields["target"])[:512]
            audit.record(store, action=action, actor=self.client_name, address=self.client_address[0], **fields)

        def _health(self, **more: Any) -> dict:
            return {
                "service": "langtrail-collector",
                "version": __version__,
                "format": wire.WIRE_VERSION,
                "max_body": max_body,
                "client": self.client_name,
                **more,
            }

        # ------------------------------------------ reads, with a policy
        def _get_with_policy(self) -> None:
            """Answer a read under the access policy, entering it in the audit log before anything is sent."""
            assert policy_file is not None
            policy = policy_file.current()
            names = self.peer_names
            path = urlsplit(self.path).path
            if not policy.known(names):
                self._audit("request", target=path, outcome="denied", detail={"reason": "no entry in the access policy"})
                return self._json(HTTPStatus.FORBIDDEN, {"error": _NO_ENTRY})
            if path == wire.HEALTH_PATH:
                self._audit("check.health")
                return self._json(HTTPStatus.OK, self._health(access=policy.describe(names)))
            render.NAV_EXTRA.set(' &nbsp; <a href="/audit">Audit log</a>' if policy.is_admin(names) else "")
            try:
                status, body, extra, entry = self._route_with_policy(policy, names)
                if entry is not None:
                    self._audit(**entry)  # no entry, no page: a read that cannot be recorded is not served
            except Exception:
                logger.exception("viewer error")
                status, body, extra = HTTPStatus.INTERNAL_SERVER_ERROR, render.page_not_found("Internal error; see the terminal."), None
            self._send(status, body, extra=extra)

        def _route_with_policy(self, policy: access.Policy, names: list[str]) -> tuple[int, str, Optional[dict], Optional[dict]]:
            """Like the viewer's ``route``, plus the audit entry for the request (``None`` for an unknown path).

            Something the caller may not see gets the same answer as something
            that does not exist, so the pages cannot be used to find out what
            is there.
            """
            parts = urlsplit(self.path)
            segments = [unquote(s) for s in parts.path.split("/") if s]
            query = {k: v[-1] for k, v in parse_qs(parts.query).items()}
            admin = policy.is_admin(names)
            hidden = (HTTPStatus.NOT_FOUND, render.page_not_found(parts.path), None)

            def served(action: str, target: Optional[str] = None, **detail: Any) -> tuple:
                status, body, extra = base.route(self)
                outcome = "allowed" if status == HTTPStatus.OK else "not_found"
                return status, body, extra, {"action": action, "target": target, "outcome": outcome, "detail": detail or None}

            def denied(action: str, target: Optional[str] = None) -> tuple:
                return (*hidden, {"action": action, "target": target, "outcome": "denied"})

            if not segments:
                page = render.page_projects(store, visible=None if admin else lambda name: policy.can_read(names, name))
                return HTTPStatus.OK, page, None, {"action": "read.projects"}
            if segments == ["audit"]:
                if not admin:
                    return denied("read.audit")
                try:
                    offset = max(0, int(query.get("offset", "0")))
                except ValueError:
                    offset = 0
                page = audit.page(
                    store, actor=query.get("actor", ""), action=query.get("action", ""),
                    outcome=query.get("outcome", ""), offset=offset,
                )
                return HTTPStatus.OK, page, None, {"action": "read.audit"}
            if len(segments) == 2 and segments[0] in ("projects", "assessments"):
                action = "read.project" if segments[0] == "projects" else "read.assessment"
                if not policy.can_read(names, segments[1]):
                    return denied(action, segments[1])
                return served(action, segments[1])
            if segments[0] == "projects" and (
                (len(segments) == 3 and segments[2] == "map") or (len(segments) == 4 and segments[2] == "components")
            ):
                # The call map and the component pages show only this project's runs, so reading
                # the project is what they need. The entry names the project, not the component:
                # the audit log holds no run names.
                action = "read.map" if segments[2] == "map" else "read.component"
                if not policy.can_read(names, segments[1]):
                    return denied(action, segments[1])
                return served(action, segments[1])
            if len(segments) == 2 and segments[0] in ("traces", "export"):
                action = "read.trace" if segments[0] == "traces" else "export.trace"
                projects = [
                    row["name"]
                    for row in store.query(
                        "SELECT DISTINCT p.name FROM runs r LEFT JOIN projects p ON p.id = r.project_id WHERE r.trace_id = ?",
                        (segments[1],),
                    )
                ]
                # A trace is shown whole or not at all: every project it has runs in must be readable.
                if any(not policy.can_read(names, name) for name in projects):
                    return denied(action, segments[1])
                return served(action, segments[1], projects=sorted(name or "" for name in projects))
            if segments[0] == "datasets" and len(segments) <= 2:
                # Datasets do not belong to a project, so only administrators see them.
                action, target = ("read.datasets", None) if len(segments) == 1 else ("read.dataset", segments[1])
                return served(action, target) if admin else denied(action, target)
            return (*hidden, None)

        # ----------------------------------------------------------- reads
        def do_GET(self) -> None:  # noqa: N802 - stdlib naming
            if policy_file is not None and self.host_allowed():
                return self._get_with_policy()
            if self.host_allowed() and not self.authorized():
                self._json(HTTPStatus.FORBIDDEN, {"error": "this client certificate is not on the collector's allow list"})
                return
            if self.host_allowed() and urlsplit(self.path).path == wire.HEALTH_PATH:
                self._json(HTTPStatus.OK, self._health())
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

        def _refuse(self, status: int, reason: str, *, body_read: bool = False) -> None:
            if not body_read:
                self._discard_body()
            if policy_file is not None:
                known = policy_file.current().known(self.peer_names)
                self._audit(
                    "write.batch" if known else "request",
                    target=None if known else urlsplit(self.path).path,
                    outcome="refused" if known else "denied",
                    detail={"reason": reason},
                )
            self._json(status, {"error": reason})

        def do_POST(self) -> None:  # noqa: N802 - stdlib naming
            if not self.host_allowed():
                return self._refuse(HTTPStatus.FORBIDDEN, "forbidden host")
            if not self.authorized():
                return self._refuse(HTTPStatus.FORBIDDEN, "this client certificate is not on the collector's allow list")
            policy = policy_file.current() if policy_file is not None else None
            if policy is not None and not policy.known(self.peer_names):
                return self._refuse(HTTPStatus.FORBIDDEN, _NO_ENTRY)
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
                return self._refuse(HTTPStatus.BAD_REQUEST, "the request body ended early", body_read=True)
            try:
                client, raw_ops = wire.decode_body(json.loads(body))
            except wire.WireError as exc:
                return self._refuse(HTTPStatus.BAD_REQUEST, str(exc), body_read=True)
            except (ValueError, RecursionError):
                return self._refuse(HTTPStatus.BAD_REQUEST, "the request body is not valid JSON", body_read=True)
            source = {"received_at": now_iso(), "address": self.client_address[0]}
            if client.get("host"):
                source["host"] = client["host"]  # what the sender calls itself; not verified
            if self.client_name:
                source["certificate"] = self.client_name  # verified during the TLS handshake
            try:
                if policy is not None:
                    guard = access.WriteGuard(policy, self.peer_names)
                    result = ingest_guarded(
                        store, raw_ops, source, guard, actor=self.client_name, address=self.client_address[0]
                    )
                else:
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
    access_file: Optional[str] = None,
) -> CollectorServer:
    """Build the server, refusing any combination of settings that would expose records by accident.

    ``store`` may be a database path; the file is then opened only once the settings have passed.
    ``access_file`` turns on the access policy and, with it, the audit log.
    """
    names = frozenset(allow_cns) if allow_cns else None
    if access_file and not client_ca:
        raise ValueError("--access needs --client-ca: permissions are granted to verified certificate names")
    if access_file and names:
        raise ValueError("--access and --allow-cn both say who may connect; list the certificates in the policy file instead")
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
    policy_file = None
    if access_file:
        try:
            policy_file = access.PolicyFile(access_file)  # checked before the database is opened
        except access.PolicyError as exc:
            raise ValueError(f"--access: {exc}") from exc
    if not isinstance(store, Store):
        store = Store(store)
    if policy_file is not None:
        audit.ensure(store)
        opened = store
        policy_file._on_event = lambda action, detail: audit.record(opened, action=action, detail=detail)
    handler = make_handler(
        store, allow_cns=names, max_body=int(max_body), tls=context is not None, policy_file=policy_file
    )
    server = CollectorServer((host, port), handler, store=store, ssl_context=context)
    server.policy_file = policy_file
    if policy_file is not None:
        policy = policy_file.current()
        audit.record(
            store,
            action="collector.started",
            detail={
                "version": __version__,
                "listen": f"{server.server_address[0]}:{server.server_address[1]}",
                "policy": policy_file.path,
                "policy_sha256": policy.digest,
                "clients": len(policy.clients),
            },
        )
    return server


def describe(server: CollectorServer, *, client_ca: Optional[str], allow_cns: Optional[Iterable[str]]) -> str:
    """The lines ``langtrail collect`` prints when it starts, so the operator sees what was opened to whom."""
    store = server.store
    host, port = server.server_address[0], server.server_address[1]
    shown = f"[{host}]" if ":" in str(host) else host
    scheme = "https" if server.ssl_context is not None else "http"
    audit_line = ""
    if server.policy_file is not None:
        policy = server.policy_file.current()
        who = (
            f"clients with a certificate from {client_ca}, each limited to what {server.policy_file.path} "
            f"grants it ({len(policy.clients)} certificates listed)"
        )
        top = audit.head(store)
        audit_line = f"  audit log: on; head of the chain is entry {top[0]}, hash {top[1]}\n" if top else ""
    elif server.ssl_context is None:
        who = "this machine only (loopback, no TLS)"
    elif client_ca:
        names = sorted(allow_cns or ())
        who = "clients with a certificate from " + client_ca
        if names:
            who += ", limited to: " + ", ".join(names)
    else:
        who = "ANYONE who can reach this address (--allow-anonymous)"
    return (
        f"langtrail collector on {scheme}://{shown}:{port}/  (database: {store.path})\n"
        f"  who can read and add records: {who}\n"
        f"{audit_line}"
        f"  ledgers send to it with LANGTRAIL_ENDPOINT={scheme}://<this host>:{port}\n"
        "  Ctrl+C to stop"
    )


def _stop_on_sigterm() -> None:
    """Make ``kill`` and a service manager's stop end the collector the way Ctrl+C does, shutdown entry included."""

    def stop(signum: int, frame: Any) -> None:
        raise KeyboardInterrupt

    try:
        signal.signal(signal.SIGTERM, stop)
    except ValueError:  # pragma: no cover - not the main thread
        pass


def collect(db_path: str, **options: Any) -> None:
    server = make_collector(db_path, **options)
    _stop_on_sigterm()
    print(describe(server, client_ca=options.get("client_ca"), allow_cns=options.get("allow_cns")), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        if server.policy_file is not None:
            try:
                audit.record(server.store, action="collector.stopped")
            except Exception:  # pragma: no cover - best effort on the way out
                logger.exception("could not enter the shutdown in the audit log")

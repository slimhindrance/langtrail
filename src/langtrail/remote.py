# Copyright 2026 Chris Lindeman
# SPDX-License-Identifier: Apache-2.0

"""Sending records to a collector.

This module is imported only when a ledger is given an endpoint
(``LANGTRAIL_ENDPOINT`` or ``Ledger(endpoint=...)``) or by ``langtrail push``.
Without an endpoint langtrail never loads it and makes no network calls.

How it works: the ledger writes every record to the local database exactly as
before and, in the same transaction, queues a copy in an ``outbox`` table. A
background thread sends the outbox to the collector in order and removes what
the collector accepted. If the collector cannot be reached the records simply
wait: nothing is lost, and nothing in the application slows down or fails.

It connects to the one host in the endpoint and nowhere else: redirects are
not followed and proxy environment variables are not used.
"""

from __future__ import annotations

import http.client
import json
import logging
import os
import socket
import threading
import time
import uuid
import weakref
from dataclasses import dataclass
from typing import Any, Optional
from urllib.parse import urlsplit

from langtrail import _net, config, wire
from langtrail._version import __version__
from langtrail.store import Store, now_iso

logger = logging.getLogger(__name__)

_OK, _RETRY, _REFUSED = "ok", "retry", "refused"
_MAX_RESPONSE = 1024 * 1024


@dataclass(frozen=True)
class RemoteConfig:
    """Where the collector is and how to reach it."""

    endpoint: str
    scheme: str
    host: str
    port: int
    base_path: str
    ca_file: Optional[str]
    client_cert: Optional[str]
    client_key: Optional[str]
    timeout: float
    flush_timeout: float

    @classmethod
    def resolve(
        cls,
        endpoint: str,
        *,
        ca_file: Optional[str] = None,
        client_cert: Optional[str] = None,
        client_key: Optional[str] = None,
        timeout: Optional[float] = None,
        flush_timeout: Optional[float] = None,
    ) -> "RemoteConfig":
        """Check the settings; arguments left as ``None`` fall back to the ``LANGTRAIL_*`` variables."""
        parts = urlsplit(endpoint.strip())
        if parts.scheme not in ("https", "http") or not parts.hostname:
            raise ValueError(f"the collector endpoint must look like https://host:port, got {endpoint!r}")
        if parts.username or parts.password:
            raise ValueError("the collector endpoint must not contain a user name or password")
        if parts.query or parts.fragment:
            raise ValueError("the collector endpoint must not contain a query or fragment")
        host = parts.hostname
        if parts.scheme == "http" and not _net.is_loopback(host):
            raise ValueError(
                f"refusing to send records to {host} without TLS: use an https:// endpoint "
                "(plain http:// is accepted only for a collector on this machine)"
            )
        try:
            port = parts.port or (443 if parts.scheme == "https" else 80)
        except ValueError as exc:
            raise ValueError(f"the collector endpoint has an invalid port: {endpoint!r}") from exc
        ca_file = ca_file if ca_file is not None else config.ca_file()
        client_cert = client_cert if client_cert is not None else config.client_cert()
        client_key = client_key if client_key is not None else config.client_key()
        if client_key and not client_cert:
            raise ValueError("a client key was given without a client certificate")
        for label, path in (("CA", ca_file), ("client certificate", client_cert), ("client key", client_key)):
            if path and not os.path.isfile(os.path.expanduser(path)):
                raise ValueError(f"{label} file not found: {path}")
        expand = lambda p: os.path.expanduser(p) if p else None  # noqa: E731
        return cls(
            endpoint=endpoint.strip(),
            scheme=parts.scheme,
            host=host,
            port=port,
            base_path=parts.path.rstrip("/"),
            ca_file=expand(ca_file),
            client_cert=expand(client_cert),
            client_key=expand(client_key),
            timeout=config.timeout() if timeout is None else float(timeout),
            flush_timeout=config.flush_timeout() if flush_timeout is None else float(flush_timeout),
        )

    @property
    def address(self) -> str:
        return f"{self.host}:{self.port}"


_FORWARDERS: "weakref.WeakSet[Forwarder]" = weakref.WeakSet()


def _after_fork_in_child() -> None:
    for forwarder in list(_FORWARDERS):
        forwarder._reset_after_fork()


if hasattr(os, "register_at_fork"):  # not on Windows, which has no fork()
    os.register_at_fork(after_in_child=_after_fork_in_child)


class Forwarder:
    """Sends one database's outbox to a collector, in order, from a background thread."""

    MAX_OPS = 200  # operations per request
    MAX_BYTES = 4 * 1024 * 1024  # approximate request size
    BACKOFF_MAX = 60.0  # longest wait between attempts while the collector is unreachable
    IDLE_CHECK = 30.0  # how often an idle forwarder looks for records another process left behind
    STANDBY_PATIENCE = 1.0  # how long drain() waits on another process's sender without seeing progress

    def __init__(self, store: Store, cfg: RemoteConfig, *, background: bool = True) -> None:
        """``background=False`` (``langtrail push``) never starts a thread and leaves the database's tables alone."""
        self.store = store
        self.cfg = cfg
        self.owner = uuid.uuid4().hex
        self._context = None
        if cfg.scheme == "https":
            try:
                self._context = _net.client_context(cfg.ca_file, cfg.client_cert, cfg.client_key)
            except (OSError, ValueError) as exc:  # ssl.SSLError is an OSError
                raise ValueError(f"cannot load the TLS files for the collector: {exc}") from exc
        self._client = {"host": socket.gethostname(), "sdk_version": __version__}
        self._conn: Optional[http.client.HTTPConnection] = None
        self._lease_ttl = max(30.0, cfg.timeout * 3)
        self._cond = threading.Condition()
        self._data = False  # new records may be waiting
        self._kicked = False  # try now, even during a backoff
        self._stopped = not background
        self._started = 0  # sending attempts begun
        self._finished = 0  # the number of the last one that ended
        self._state = "empty"  # and how it ended
        self._thread: Optional[threading.Thread] = None
        self._pump_lock = threading.Lock()
        self._warned = False
        _FORWARDERS.add(self)
        if background:
            store.enable_outbox()
            if store.query_one("SELECT 1 FROM outbox LIMIT 1") is not None:
                self.notify()  # records an earlier run could not deliver

    def _reset_after_fork(self) -> None:
        """In a forked child: become a separate sender instead of a copy of the parent's.

        The thread did not survive the fork, the locks may have been copied
        while held, and the connection and the lease identity still belong to
        the parent. Start over with our own.
        """
        self.owner = uuid.uuid4().hex
        self._cond = threading.Condition()
        self._pump_lock = threading.Lock()
        self._thread = None
        self._kicked = False
        self._warned = False
        conn, self._conn = self._conn, None
        if conn is not None and conn.sock is not None:
            # Close our copy of the descriptor only. No TLS shutdown is sent, so
            # the parent's connection carries on undisturbed.
            try:
                conn.sock.close()
            except OSError:  # pragma: no cover
                pass

    # ------------------------------------------------------------- the thread
    def notify(self) -> None:
        """Tell the forwarder that records were queued; starts the thread on first use."""
        with self._cond:
            self._data = True
            self._cond.notify_all()
            if self._stopped or (self._thread is not None and self._thread.is_alive()):
                return
            try:
                self._thread = threading.Thread(target=self._loop, name="langtrail-forwarder", daemon=True)
                self._thread.start()
            except RuntimeError:  # the interpreter is shutting down; drain() sends from the caller's thread
                self._thread = None

    def _loop(self) -> None:
        try:
            self._run()
        finally:
            self.store.close()  # this thread's database connection

    def _run(self) -> None:
        backoff = 0.0
        while True:
            with self._cond:
                if self._stopped:
                    return
                self._data = False
                self._kicked = False
                self._started += 1
                number = self._started
            try:
                status = self._pump_once()
            except Exception:
                logger.exception("langtrail: sending to the collector failed unexpectedly")
                status = "failed"
            with self._cond:
                self._finished = number
                self._state = status
                self._cond.notify_all()
                if status == "sent":
                    backoff = 0.0
                    continue
                if status == "failed":
                    backoff = min(self.BACKOFF_MAX, backoff * 2 or 1.0)
                    # New records do not cut a backoff short; a drain or a stop does.
                    self._cond.wait_for(lambda: self._stopped or self._kicked, backoff)
                elif status == "standby":
                    self._cond.wait_for(lambda: self._stopped or self._kicked, 2.0)
                else:
                    self._cond.wait_for(lambda: self._stopped or self._kicked or self._data, self.IDLE_CHECK)

    def drain(self, timeout: float) -> int:
        """Keep sending for up to ``timeout`` seconds. Returns how many records are still waiting.

        Returns early when waiting longer cannot help: the collector is
        unreachable, or another process holds this database's lease and is not
        getting anywhere either.
        """
        deadline = time.monotonic() + max(0.0, timeout)
        fewest: Optional[int] = None
        progress_at = time.monotonic()
        while True:
            pending = self.store.outbox_count()
            if pending == 0:
                return 0
            now = time.monotonic()
            if fewest is None or pending < fewest:
                fewest, progress_at = pending, now
            if now >= deadline:
                return pending
            status = self._attempt(deadline - now)
            if status == "failed":
                return self.store.outbox_count()
            if status == "standby":
                # Another process is the one sending. Give it time while the outbox keeps shrinking.
                if time.monotonic() - progress_at > self.STANDBY_PATIENCE:
                    return self.store.outbox_count()
                time.sleep(0.05)

    def _attempt(self, timeout: float) -> str:
        """One sending attempt now, by the thread if it is running, otherwise by the caller. Returns its outcome."""
        thread = self._thread
        if thread is not None and thread.is_alive() and threading.current_thread() is not thread:
            with self._cond:
                # Wait for an attempt that begins after this call. One already under way
                # started earlier and says nothing about whether the collector answers now.
                begun = self._started
                self._kicked = True
                self._cond.notify_all()
                self._cond.wait_for(lambda: self._finished > begun, timeout)
                return self._state if self._finished > begun else "sent"  # no verdict yet: let the caller look again
        try:
            return self._pump_once()
        except Exception:
            logger.exception("langtrail: sending to the collector failed unexpectedly")
            return "failed"

    def close(self, timeout: float = 10.0) -> None:
        """Stop the thread. Records still in the outbox stay there."""
        with self._cond:
            self._stopped = True
            self._cond.notify_all()
            thread = self._thread
        if thread is not None and thread.is_alive() and threading.current_thread() is not thread:
            thread.join(timeout)
        with self._pump_lock:
            self._drop_connection()

    # ---------------------------------------------------------------- sending
    def _pump_once(self) -> str:
        """Send one batch. Returns ``sent``, ``empty``, ``failed`` or ``standby`` (another sender holds the lease)."""
        with self._pump_lock:
            store = self.store
            if store.query_one("SELECT 1 FROM outbox LIMIT 1") is None:
                return "empty"
            if not store.lease_acquire(self.owner, self._lease_ttl):
                return "standby"
            try:
                rows = store.outbox_peek(self.MAX_OPS, self.MAX_BYTES)
                if not rows:
                    return "empty"
                return self._deliver(rows)
            finally:
                try:
                    store.lease_release(self.owner)
                except Exception:  # pragma: no cover - the lease then simply expires
                    logger.debug("langtrail: could not release the outbox lease", exc_info=True)

    def _deliver(self, rows: list[tuple[int, str]]) -> str:
        outcome = self._post([op for _, op in rows])
        if outcome == _OK:
            self.store.outbox_delete(seq for seq, _ in rows)
            return "sent"
        if outcome == _RETRY:
            return "failed"
        # The collector refused the request as a whole. Send the records one at
        # a time so that only the one it cannot accept is given up on.
        if len(rows) > 1:
            for seq, op in rows:
                self.store.lease_acquire(self.owner, self._lease_ttl)
                outcome = self._post([op])
                if outcome == _RETRY:
                    return "failed"
                if outcome == _REFUSED:
                    self._log_refused()
                self.store.outbox_delete([seq])
            return "sent"
        self._log_refused()
        self.store.outbox_delete([rows[0][0]])
        return "sent"

    @staticmethod
    def _log_refused() -> None:
        logger.error(
            "langtrail: the collector refused a record and it will not be sent again; "
            "it is still in the local database"
        )

    def _connection(self) -> http.client.HTTPConnection:
        if self._conn is None:
            if self._context is not None:
                self._conn = http.client.HTTPSConnection(
                    self.cfg.host, self.cfg.port, timeout=self.cfg.timeout, context=self._context
                )
            else:
                self._conn = http.client.HTTPConnection(self.cfg.host, self.cfg.port, timeout=self.cfg.timeout)
        return self._conn

    def _drop_connection(self) -> None:
        conn, self._conn = self._conn, None
        if conn is not None:
            try:
                conn.close()
            except Exception:  # pragma: no cover
                pass

    def _request(self, method: str, path: str, body: Optional[bytes] = None) -> tuple[int, bytes]:
        headers = {"User-Agent": f"langtrail/{__version__}", "Accept": "application/json"}
        if body is not None:
            headers["Content-Type"] = "application/json"
        for attempt in (0, 1):
            reused = self._conn is not None and self._conn.sock is not None
            try:
                conn = self._connection()
                conn.request(method, self.cfg.base_path + path, body=body, headers=headers)
                response = conn.getresponse()
                data = response.read(_MAX_RESPONSE + 1)
                if response.will_close or len(data) > _MAX_RESPONSE:
                    self._drop_connection()
                return response.status, data
            except (OSError, http.client.HTTPException):
                self._drop_connection()
                # A kept-alive connection the collector has since closed fails on
                # first use; one fresh attempt tells that apart from an outage.
                if attempt == 0 and reused:
                    continue
                raise
        raise AssertionError("unreachable")  # pragma: no cover

    def _post(self, ops: list[str]) -> str:
        try:
            status, data = self._request("POST", wire.BATCH_PATH, wire.build_body(self._client, ops))
        except (OSError, http.client.HTTPException) as exc:
            self._report_failure(f"{type(exc).__name__}: {exc}")
            return _RETRY
        if status == 200:
            self._report_success()
            try:
                rejected = json.loads(data).get("rejected") or []
            except (ValueError, AttributeError):
                rejected = []
            for item in rejected if isinstance(rejected, list) else []:
                reason = item.get("error") if isinstance(item, dict) else None
                logger.warning("langtrail: the collector did not store a record: %s", reason or "no reason given")
            return _OK
        if status in (400, 413, 422):
            self._report_success()  # it answered; the request is what was wrong
            return _REFUSED
        hint = ""
        if status in (401, 403):
            hint = " (the collector does not accept this client's certificate)"
        elif 300 <= status < 400:
            hint = " (redirects are not followed; point the endpoint at the collector itself)"
        elif status in (404, 405):
            hint = " (is the endpoint a langtrail collector?)"
        self._report_failure(f"HTTP {status}{hint}")
        return _RETRY

    def _report_failure(self, reason: str) -> None:
        if self._warned:
            logger.debug("langtrail: collector at %s still unavailable: %s", self.cfg.address, reason)
            return
        self._warned = True
        logger.warning(
            "langtrail: cannot deliver records to the collector at %s: %s. "
            "They are kept in the local outbox and sending is retried.",
            self.cfg.address,
            reason,
        )

    def _report_success(self) -> None:
        if self._warned:
            self._warned = False
            logger.info("langtrail: the collector at %s is reachable again", self.cfg.address)

    def health(self) -> dict:
        """Ask the collector who it is (``langtrail push --check``). Raises if it cannot be reached."""
        with self._pump_lock:
            status, data = self._request("GET", wire.HEALTH_PATH)
        if status != 200:
            raise ConnectionError(f"the collector answered HTTP {status}")
        try:
            info = json.loads(data)
        except ValueError:
            info = None
        if not isinstance(info, dict) or info.get("service") != "langtrail-collector":
            raise ConnectionError("the endpoint answered, but it is not a langtrail collector")
        return info


# ------------------------------------------------------------ langtrail push
def check(store: Store, cfg: RemoteConfig) -> dict[str, Any]:
    """Reach the collector without sending or changing anything. Raises if it cannot be reached."""
    forwarder = Forwarder(store, cfg, background=False)
    try:
        info = forwarder.health()
    finally:
        forwarder.close()
    info["waiting"] = store.outbox_count() if store.has_outbox() else 0
    return info


def enqueue_everything(store: Store) -> int:
    """Queue every run and feedback record in the database for the collector. Returns how many."""
    store.enable_outbox()
    projects = {row["id"]: row["name"] for row in store.query("SELECT id, name FROM projects")}
    count = 0
    last = 0
    while True:
        rows = store.query("SELECT rowid AS _rowid, * FROM runs WHERE rowid > ? ORDER BY rowid LIMIT 200", (last,))
        if not rows:
            break
        last = rows[-1]["_rowid"]
        ids = [row["id"] for row in rows]
        attachments: dict[str, list] = {}
        for att in store.query(
            f"SELECT run_id, name, mime_type, data FROM attachments WHERE run_id IN ({','.join('?' for _ in ids)})",
            ids,
        ):
            attachments.setdefault(att["run_id"], []).append((att["name"], att["mime_type"], bytes(att["data"])))
        with store.transaction() as conn:
            for row in rows:
                project = projects.get(row["project_id"]) or config.DEFAULT_PROJECT
                text = wire.encode_stored_run(row, project, attachments.get(row["id"], []))
                conn.execute("INSERT INTO outbox (created_at, op) VALUES (?, ?)", (now_iso(), text))
                count += 1
    last = 0
    while True:
        rows = store.query("SELECT rowid AS _rowid, * FROM feedback WHERE rowid > ? ORDER BY rowid LIMIT 500", (last,))
        if not rows:
            break
        last = rows[-1]["_rowid"]
        with store.transaction() as conn:
            for row in rows:
                text = wire.encode_stored_feedback(row, projects.get(row["project_id"]))
                conn.execute("INSERT INTO outbox (created_at, op) VALUES (?, ?)", (now_iso(), text))
                count += 1
    return count


def push(store: Store, cfg: RemoteConfig, *, everything: bool = False, wait: float = 30.0) -> dict[str, Any]:
    """Send what is waiting in a database's outbox, from the calling thread.

    With ``everything`` the whole database is queued first, which is how a
    record made without an endpoint gets to a collector. Sending a record twice
    is harmless: the collector stores each one under its id.
    """
    forwarder = Forwarder(store, cfg, background=False)
    try:
        store.enable_outbox()
        queued = enqueue_everything(store) if everything else 0
        before = store.outbox_count()
        deadline = time.monotonic() + wait
        status = "empty"
        while True:
            status = forwarder._pump_once()
            if status == "sent":
                continue
            if status == "standby" and time.monotonic() < deadline:
                time.sleep(0.5)
                continue
            break
        remaining = store.outbox_count()
        return {"queued": queued, "sent": max(0, before - remaining), "remaining": remaining, "status": status}
    finally:
        forwarder.close()

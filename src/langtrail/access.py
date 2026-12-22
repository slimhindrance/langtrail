# Copyright 2026 Chris Lindeman
# SPDX-License-Identifier: Apache-2.0

"""Who may do what on a collector: the access policy.

``langtrail collect --access FILE`` reads a TOML file that lists, for each
client certificate, the projects it may read, the projects it may write, and
whether it is an administrator::

    [clients."checkout-service"]        # the certificate's common name
    write = ["checkout"]

    [clients."search-service"]
    write = ["search-*"]                # * matches any run of characters

    [clients."DOE.JANE.Q.1234567890"]
    read = ["checkout", "search-*"]

    [clients."collector-admin"]
    admin = true                        # read and write everything; see the audit log

Anything not granted is refused: a certificate with no entry can do nothing,
and an entry without ``read`` cannot open a single page.

Names are the certificate common names the collector verified during the TLS
handshake, which is why a policy requires ``--client-ca``.

Only the collector imports this module.
"""

from __future__ import annotations

import functools
import hashlib
import logging
import os
import re
import sqlite3
import threading
import time
import tomllib
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Optional

logger = logging.getLogger(__name__)

_CLIENT_KEYS = {"read", "write", "admin"}


class PolicyError(ValueError):
    """An access policy file that cannot be used."""


@functools.lru_cache(maxsize=1024)
def _compile(pattern: str) -> "re.Pattern[str]":
    # The only special character is *. Everything else matches itself.
    return re.compile(".*".join(re.escape(part) for part in pattern.split("*")), re.DOTALL)


@dataclass(frozen=True)
class Grant:
    """What one certificate may do."""

    read: tuple[str, ...] = ()
    write: tuple[str, ...] = ()
    admin: bool = False

    def _matches(self, patterns: tuple[str, ...], project: str) -> bool:
        return any(_compile(pattern).fullmatch(project) is not None for pattern in patterns)

    def can_read(self, project: Optional[str]) -> bool:
        return self.admin or (project is not None and self._matches(self.read, project))

    def can_write(self, project: Optional[str]) -> bool:
        return self.admin or (project is not None and self._matches(self.write, project))


class Policy:
    """A parsed access policy. Immutable; a changed file produces a new one."""

    def __init__(self, clients: dict[str, Grant], digest: str = "") -> None:
        self.clients = dict(clients)
        self.digest = digest  # SHA-256 of the file's bytes, for the audit log

    @classmethod
    def parse(cls, data: bytes) -> "Policy":
        """Check a policy file's contents strictly: a typo must be an error, never a silent change in who gets in."""
        try:
            doc = tomllib.loads(data.decode("utf-8"))
        except (tomllib.TOMLDecodeError, UnicodeDecodeError) as exc:
            raise PolicyError(f"not valid TOML: {exc}") from exc
        unknown = set(doc) - {"clients"}
        if unknown:
            raise PolicyError(f"unknown top-level entries: {', '.join(sorted(unknown))} (only [clients] is understood)")
        raw_clients = doc.get("clients", {})
        if not isinstance(raw_clients, dict):
            raise PolicyError("clients must be a table of certificate names")
        clients: dict[str, Grant] = {}
        for name, raw in raw_clients.items():
            if not name:
                raise PolicyError("a client has an empty name")
            if not isinstance(raw, dict):
                raise PolicyError(f'clients."{name}" must be a table')
            unknown = set(raw) - _CLIENT_KEYS
            if unknown:
                raise PolicyError(
                    f'clients."{name}" has unknown entries: {", ".join(sorted(unknown))} (use read, write, admin)'
                )
            lists: dict[str, tuple[str, ...]] = {}
            for key in ("read", "write"):
                value = raw.get(key, [])
                if not isinstance(value, list) or not all(isinstance(item, str) and item for item in value):
                    raise PolicyError(f'clients."{name}".{key} must be a list of project names')
                lists[key] = tuple(value)
            admin = raw.get("admin", False)
            if not isinstance(admin, bool):
                raise PolicyError(f'clients."{name}".admin must be true or false')
            clients[name] = Grant(read=lists["read"], write=lists["write"], admin=admin)
        return cls(clients, hashlib.sha256(data).hexdigest())

    # A certificate can carry more than one common name; any of them may hold a grant.
    def _grants(self, names: Iterable[str]) -> list[Grant]:
        return [self.clients[name] for name in names if name in self.clients]

    def known(self, names: Iterable[str]) -> bool:
        return bool(self._grants(names))

    def is_admin(self, names: Iterable[str]) -> bool:
        return any(grant.admin for grant in self._grants(names))

    def can_read(self, names: Iterable[str], project: Optional[str]) -> bool:
        return any(grant.can_read(project) for grant in self._grants(names))

    def can_write(self, names: Iterable[str], project: Optional[str]) -> bool:
        return any(grant.can_write(project) for grant in self._grants(names))

    def describe(self, names: Iterable[str]) -> dict:
        """What a caller is allowed, in the policy's own words (shown by ``langtrail push --check``)."""
        grants = self._grants(names)
        return {
            "read": sorted({pattern for grant in grants for pattern in grant.read}),
            "write": sorted({pattern for grant in grants for pattern in grant.write}),
            "admin": any(grant.admin for grant in grants),
        }


class PolicyFile:
    """The policy on disk, re-read when the file changes.

    A changed file that does not parse is not applied: the last good policy
    stays in force and ``on_event`` is told, so a typo can lock nobody out and
    let nobody in.
    """

    CHECK_EVERY = 1.0  # seconds between looks at the file

    def __init__(self, path: str, on_event: Optional[Callable[[str, dict], None]] = None) -> None:
        self.path = os.path.abspath(os.path.expanduser(path))
        self._on_event = on_event
        self._lock = threading.Lock()
        self._policy, self._stamp = self._read()  # raises PolicyError: a collector does not start on a bad policy
        self._checked = time.monotonic()
        self._warn_if_writable_by_others()

    def _read(self) -> tuple[Policy, tuple[int, int]]:
        try:
            with open(self.path, "rb") as handle:
                info = os.fstat(handle.fileno())
                data = handle.read()
        except OSError as exc:
            raise PolicyError(f"cannot read {self.path}: {exc.strerror or exc}") from exc
        try:
            return Policy.parse(data), (info.st_mtime_ns, info.st_size)
        except PolicyError as exc:
            raise PolicyError(f"{self.path}: {exc}") from None

    def _warn_if_writable_by_others(self) -> None:
        try:
            mode = os.stat(self.path).st_mode
        except OSError:  # pragma: no cover
            return
        if os.name == "posix" and mode & 0o022:
            logger.warning(
                "the access policy %s can be changed by other accounts on this machine; "
                "anyone who can edit it can grant themselves access",
                self.path,
            )

    def current(self) -> Policy:
        with self._lock:
            now = time.monotonic()
            if now - self._checked < self.CHECK_EVERY:
                return self._policy
            self._checked = now
            try:
                info = os.stat(self.path)
                stamp = (info.st_mtime_ns, info.st_size)
            except OSError:
                stamp = (-1, -1)  # gone or unreadable: handled below, once
            if stamp == self._stamp:
                return self._policy
            try:
                policy, stamp = self._read()
            except PolicyError as exc:
                self._stamp = stamp  # do not report the same broken file every second
                logger.error("access policy not reloaded, the previous one stays in force: %s", exc)
                self._emit("policy.reload_failed", {"reason": str(exc), "in_force": self._policy.digest})
                return self._policy
            self._policy, self._stamp = policy, stamp
            logger.info("access policy reloaded from %s (%d clients)", self.path, len(policy.clients))
            self._emit("policy.loaded", {"sha256": policy.digest, "clients": len(policy.clients)})
            return policy

    def _emit(self, action: str, detail: dict) -> None:
        if self._on_event is not None:
            try:
                self._on_event(action, detail)
            except Exception:  # pragma: no cover - the audit log failing must not break policy checks
                logger.exception("could not record %s", action)


# ------------------------------------------------------------------- writes
@dataclass(frozen=True)
class Decision:
    """Whether one record may be stored, and which project it counts against."""

    project: Optional[str]
    reason: Optional[str] = None  # why not; None means allowed

    @property
    def allowed(self) -> bool:
        return self.reason is None


class WriteGuard:
    """Decides, record by record, whether a sender may store it.

    Naming a project you may write to is not enough. A record can also touch
    things that already exist: it can overwrite a run with the same id, join a
    trace, or attach feedback to someone else's run. So each check looks at
    what is in the database and requires write access to every project the
    record would touch. It runs on the connection that is doing the writing,
    inside the same transaction, so it sees the records stored just before it
    in the same request.
    """

    def __init__(self, policy: Policy, names: Iterable[str]) -> None:
        self.policy = policy
        self.names = list(names)

    def _may(self, project: Optional[str]) -> bool:
        return self.policy.can_write(self.names, project)

    @staticmethod
    def _run_project(conn: sqlite3.Connection, run_id: Any) -> tuple[bool, Optional[str]]:
        row = conn.execute(
            "SELECT p.name FROM runs r LEFT JOIN projects p ON p.id = r.project_id WHERE r.id = ?", (run_id,)
        ).fetchone()
        return (row is not None, row[0] if row is not None else None)

    @staticmethod
    def _trace_projects(conn: sqlite3.Connection, trace_id: Any) -> list[Optional[str]]:
        rows = conn.execute(
            "SELECT DISTINCT p.name FROM runs r LEFT JOIN projects p ON p.id = r.project_id WHERE r.trace_id = ?",
            (trace_id,),
        ).fetchall()
        return [row[0] for row in rows]

    def check(self, conn: sqlite3.Connection, kind: str, payload: dict) -> Decision:
        row = payload["row"]
        if kind == "run_create":
            project = payload["project"]
            if not self._may(project):
                return Decision(project, f"this certificate may not write to project {project!r}")
            exists, current = self._run_project(conn, row["id"])
            if exists and not self._may(current):
                return Decision(project, "a run with this id already exists and is not yours to change")
            if any(not self._may(other) for other in self._trace_projects(conn, row["trace_id"])):
                return Decision(project, "this trace has runs in a project this certificate may not write to")
            return Decision(current if exists else project)
        if kind == "run_update":
            exists, current = self._run_project(conn, row["id"])
            if not exists:
                return Decision(None)  # nothing to change; the store drops the update
            if not self._may(current):
                return Decision(current, "this run is in a project this certificate may not write to")
            if row.get("trace_id") is not None and any(
                not self._may(other) for other in self._trace_projects(conn, row["trace_id"])
            ):
                return Decision(current, "this trace has runs in a project this certificate may not write to")
            return Decision(current)
        if kind == "feedback":
            return self._check_feedback(conn, row, payload.get("project"))
        return Decision(None, f"unknown operation {kind!r}")  # pragma: no cover - wire.decode_op refuses these

    def _check_feedback(self, conn: sqlite3.Connection, row: dict, project: Optional[str]) -> Decision:
        existing = conn.execute(
            "SELECT r.id IS NOT NULL, rp.name, fp.name FROM feedback f "
            "LEFT JOIN runs r ON r.id = f.run_id LEFT JOIN projects rp ON rp.id = r.project_id "
            "LEFT JOIN projects fp ON fp.id = f.project_id WHERE f.id = ?",
            (row["id"],),
        ).fetchone()
        if existing is not None:
            # Replacing feedback that is already stored needs write access to wherever it is attached.
            has_run, run_project, own_project = existing
            touched: list[Optional[str]] = []
            if has_run:
                touched.append(run_project)
            if own_project is not None:
                touched.append(own_project)
            if not touched:
                touched.append(None)  # attached to nothing we know of: only an administrator may replace it
            if any(not self._may(name) for name in touched):
                return Decision(project, "feedback with this id already exists and is not yours to change")
        target: Optional[str] = None
        if row.get("run_id") is not None:
            exists, target = self._run_project(conn, row["run_id"])
            if not exists:
                return Decision(project, "this feedback is for a run the collector does not have")
            if not self._may(target):
                return Decision(target, "this feedback is for a run in a project this certificate may not write to")
        if project is not None:
            if not self._may(project):
                return Decision(project, f"this certificate may not write to project {project!r}")
            target = target or project
        if row.get("run_id") is None and project is None:
            return Decision(None, "feedback must be for a run or a project")
        return Decision(target)

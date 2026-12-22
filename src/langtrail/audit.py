# Copyright 2026 Chris Lindeman
# SPDX-License-Identifier: Apache-2.0

"""The collector's audit log: who did what, when, from where, and whether it was allowed.

A collector started with ``--access`` writes one entry here for every request
it answers, every connection it turns away and every change of policy. Entries
say who (the certificate name verified in the TLS handshake), from which
address, what was asked for and how it ended. They never contain the content
of a record.

The entries form a chain. Each one stores the SHA-256 of the one before it
together with its own fields::

    hash = SHA-256( prev_hash + "\\n" + JSON([seq, at, actor, address, action, target, outcome, detail]) )

with the JSON written compactly (``separators=(",", ":")``, ASCII only) and
``prev_hash`` of the first entry being 64 zeros. So changing, removing or
reordering an entry breaks every hash after it, and ``langtrail audit verify``
finds the first place where that happened.

What the chain cannot do by itself: someone able to write to the database file
could alter an entry and then recompute every hash after it, or cut entries off
the end. The defence is to note the head of the chain (its last ``seq`` and
``hash``, which ``verify`` prints and the collector logs when it starts)
somewhere the collector's account cannot write, and to check it later with
``langtrail audit verify --expect SEQ:HASH``.

Only the collector and the ``langtrail audit`` command import this module.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass
from typing import Any, Iterator, Optional

from langtrail.store import Store, now_iso
from langtrail.viewer import render

GENESIS = "0" * 64

_SCHEMA = """
CREATE TABLE IF NOT EXISTS audit (
    seq INTEGER PRIMARY KEY,
    at TEXT NOT NULL,
    actor TEXT,
    address TEXT,
    action TEXT NOT NULL,
    target TEXT,
    outcome TEXT NOT NULL,
    detail TEXT,
    prev_hash TEXT NOT NULL,
    hash TEXT NOT NULL
);
"""

_FIELDS = ("seq", "at", "actor", "address", "action", "target", "outcome", "detail")


def ensure(store: Store) -> None:
    """Create the audit table (only a collector with an access policy does)."""
    store.connect().executescript(_SCHEMA)


def exists(store: Store) -> bool:
    return store.query_one("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'audit'") is not None


def entry_hash(prev_hash: str, *fields: Any) -> str:
    """The hash of one entry: ``fields`` are seq, at, actor, address, action, target, outcome, detail."""
    body = json.dumps(list(fields), separators=(",", ":"))
    return hashlib.sha256((prev_hash + "\n" + body).encode("ascii")).hexdigest()


def append(
    conn: sqlite3.Connection,
    *,
    action: str,
    actor: Optional[str] = None,
    address: Optional[str] = None,
    target: Optional[str] = None,
    outcome: str = "allowed",
    detail: Optional[dict] = None,
) -> int:
    """Add an entry on ``conn``. The caller must be inside a write transaction.

    That is what keeps the chain a chain: only one writer at a time can read
    the last entry and add the next. It also lets a request's records and its
    audit entry be committed together or not at all.
    """
    last = conn.execute("SELECT seq, hash FROM audit ORDER BY seq DESC LIMIT 1").fetchone()
    seq, prev_hash = (last[0] + 1, last[1]) if last is not None else (1, GENESIS)
    at = now_iso()
    detail_text = None if detail is None else json.dumps(detail, separators=(",", ":"), sort_keys=True)
    digest = entry_hash(prev_hash, seq, at, actor, address, action, target, outcome, detail_text)
    conn.execute(
        "INSERT INTO audit (seq, at, actor, address, action, target, outcome, detail, prev_hash, hash) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (seq, at, actor, address, action, target, outcome, detail_text, prev_hash, digest),
    )
    return seq


def record(store: Store, **fields: Any) -> int:
    """Add an entry in a transaction of its own."""
    with store.transaction() as conn:
        return append(conn, **fields)


def head(store: Store) -> Optional[tuple[int, str]]:
    """The last entry's ``(seq, hash)``: the value to note somewhere safe."""
    row = store.query_one("SELECT seq, hash FROM audit ORDER BY seq DESC LIMIT 1")
    return (row["seq"], row["hash"]) if row else None


@dataclass(frozen=True)
class Verification:
    ok: bool
    entries: int  # how many were checked before stopping
    head: Optional[tuple[int, str]]  # the last good entry
    problem: Optional[str] = None


def verify(store: Store, expect: Optional[tuple[int, str]] = None) -> Verification:
    """Walk the whole chain. With ``expect``, also require that entry ``seq`` still has that hash."""
    prev_hash, expected_seq, count = GENESIS, 1, 0
    last_good: Optional[tuple[int, str]] = None
    expected_seen = expect is None
    cursor = store.connect().execute(
        "SELECT seq, at, actor, address, action, target, outcome, detail, prev_hash, hash FROM audit ORDER BY seq"
    )
    try:
        for row in cursor:
            seq = row[0]
            if seq != expected_seq:
                gone = f"entry {expected_seq} is" if seq == expected_seq + 1 else f"entries {expected_seq} to {seq - 1} are"
                return Verification(False, count, last_good, f"{gone} missing")
            if row[8] != prev_hash:
                return Verification(False, count, last_good, f"entry {seq} does not follow entry {seq - 1}: one of them was replaced")
            if entry_hash(prev_hash, *row[:8]) != row[9]:
                return Verification(False, count, last_good, f"entry {seq} was changed after it was written")
            if expect is not None and seq == expect[0]:
                if row[9] != expect[1]:
                    return Verification(
                        False, count, last_good,
                        f"entry {seq} does not have the hash that was noted: the log was rewritten since then",
                    )
                expected_seen = True
            prev_hash, expected_seq, count, last_good = row[9], seq + 1, count + 1, (seq, row[9])
    finally:
        cursor.close()
    if not expected_seen:
        return Verification(False, count, last_good, f"entry {expect[0]} is gone: the log was cut back since it was noted")  # type: ignore[index]
    return Verification(True, count, last_good)


def entries(
    store: Store,
    *,
    limit: int = 200,
    offset: int = 0,
    actor: Optional[str] = None,
    action: Optional[str] = None,
    outcome: Optional[str] = None,
    oldest_first: bool = False,
) -> list[dict]:
    """Entries, newest first unless ``oldest_first``. ``detail`` is returned parsed."""
    where, params = [], []
    for column, value in (("actor", actor), ("action", action), ("outcome", outcome)):
        if value:
            where.append(f"{column} = ?")
            params.append(value)
    sql = "SELECT * FROM audit" + (" WHERE " + " AND ".join(where) if where else "")
    sql += f" ORDER BY seq {'ASC' if oldest_first else 'DESC'} LIMIT ? OFFSET ?"
    rows = store.query(sql, [*params, int(limit), int(offset)])
    for row in rows:
        row["detail"] = json.loads(row["detail"]) if row["detail"] else None
    return rows


def iterate(store: Store, batch: int = 1000) -> Iterator[dict]:
    """Every entry, oldest first, without loading the whole table."""
    after = 0
    while True:
        rows = store.query("SELECT * FROM audit WHERE seq > ? ORDER BY seq LIMIT ?", (after, batch))
        if not rows:
            return
        for row in rows:
            row["detail"] = json.loads(row["detail"]) if row["detail"] else None
            yield row
        after = rows[-1]["seq"]


# ---------------------------------------------------------------------- page
def _detail_html(detail: Any) -> str:
    if not detail:
        return ""
    return f'<span class="muted">{render.e(json.dumps(detail, separators=(", ", ": "), sort_keys=True))}</span>'


def page(store: Store, *, actor: str = "", action: str = "", outcome: str = "", offset: int = 0, limit: int = 200) -> str:
    """The audit log as a viewer page (administrators only; the collector checks that)."""
    e, td, url = render.e, render.td, render.url
    rows = entries(store, limit=limit, offset=offset, actor=actor or None, action=action or None, outcome=outcome or None)
    body_rows = []
    for row in rows:
        style = "err" if row["outcome"] in ("denied", "refused", "error") else "ok" if row["outcome"] == "allowed" else "muted"
        body_rows.append(
            "<tr>"
            + td(str(row["seq"]), True)
            + td(e(render.fmt_time(row["at"])))
            + td(e(row["actor"]) or f'<span class="muted">{"no certificate" if row["address"] else "the collector"}</span>')
            + td(e(row["address"]))
            + td(e(row["action"]))
            + td(e(row["target"]))
            + td(f'<span class="{style}">{e(row["outcome"])}</span>')
            + td(_detail_html(row["detail"]))
            + "</tr>"
        )
    form = (
        f'<form class="filters" method="get" action="{e(url("audit"))}">'
        f'<input type="text" name="actor" placeholder="certificate name" value="{e(actor)}">'
        f'<input type="text" name="action" placeholder="action, e.g. read.trace" value="{e(action)}">'
        f'<input type="text" name="outcome" placeholder="outcome, e.g. denied" value="{e(outcome)}">'
        '<button type="submit">Filter</button></form>'
    )
    pager = ""
    if offset:
        pager += f'<a href="{e(url("audit", actor=actor, action=action, outcome=outcome, offset=max(0, offset - limit)))}">newer</a> '
    if len(rows) == limit:
        pager += f'<a href="{e(url("audit", actor=actor, action=action, outcome=outcome, offset=offset + limit))}">older</a>'
    top = head(store)
    head_html = (
        f'<p class="muted">Head of the chain: entry {top[0]}, hash <code>{e(top[1])}</code>. '
        "Note it somewhere this collector cannot write, and check it later with "
        "<code>langtrail audit verify --expect SEQ:HASH</code>.</p>"
        if top
        else ""
    )
    headers = [("#", True), ("When", False), ("Who", False), ("From", False), ("Action", False), ("Target", False), ("Outcome", False), ("Detail", False)]
    body = (
        '<h1>Audit log</h1><p class="muted">Every request this collector answered and every connection it turned away, '
        f"newest first. Entries are chained by SHA-256.</p>{head_html}{form}"
        f"{render.table(headers, body_rows, empty='No entries match.')}<p>{pager}</p>"
    )
    return render.layout("Audit log", body)

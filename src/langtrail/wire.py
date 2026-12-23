# Copyright 2026 Chris Lindeman
# SPDX-License-Identifier: Apache-2.0

"""The format records travel in between a ledger and a collector.

Both ends use this module: the ledger encodes each stored operation for its
outbox, and the collector decodes and checks what it receives before anything
reaches its database. Nothing here opens a connection; it only converts and
validates.

A request body is one JSON object::

    {"v": 1, "client": {"host": "...", "sdk_version": "..."}, "ops": [op, ...]}

and each ``op`` is one of::

    {"kind": "run_create", "project": "name", "row": {...}, "attachments": [...]}
    {"kind": "run_update", "row": {...}, "attachments": [...]}
    {"kind": "feedback", "row": {...}, "project": "name" or null}

``row`` holds the same columns the local database stores, minus
``project_id``: project ids are local to each database, so projects travel by
name and the collector assigns its own id.
"""

from __future__ import annotations

import base64
import binascii
import datetime as dt
import json
import sqlite3
import uuid
from typing import Any, Optional

from langtrail.store import FEEDBACK_COLUMNS, RUN_COLUMNS, iso

WIRE_VERSION = 1
BATCH_PATH = "/api/v1/batch"  # POST: a request body as described above
HEALTH_PATH = "/api/v1/health"  # GET: who the collector is
MAX_OPS = 1000
MAX_NAME = 512

OP_KINDS = ("run_create", "run_update", "feedback")

_RUN_UUIDS = ("id", "example_id", "parent_id", "trace_id")
_RUN_TIMES = ("start_time", "end_time")
_RUN_INTS = ("input_tokens", "output_tokens", "total_tokens", "cache_read_tokens", "cache_creation_tokens")
_RUN_JSON = ("inputs", "outputs", "events", "tags", "extra", "spec")
_RUN_ALLOWED = frozenset(c for c in RUN_COLUMNS if c != "project_id")

_FEEDBACK_UUIDS = ("id", "run_id", "trace_id", "source_run_id", "comparative_assessment_id", "feedback_group_id")
_FEEDBACK_TIMES = ("created_at", "modified_at")
_FEEDBACK_JSON = ("value", "correction", "source_info", "feedback_config", "extra")
_FEEDBACK_ALLOWED = frozenset(c for c in FEEDBACK_COLUMNS if c != "project_id")


class WireError(ValueError):
    """A request or operation that does not follow the format."""


# ------------------------------------------------------------------ encoding
def _dumps(value: Any) -> str:
    # ASCII output, so the text is safe to store and send whatever the record contains.
    return json.dumps(value, separators=(",", ":"))


def _encode_attachments(attachments: Any) -> list[dict]:
    return [
        {"name": name, "mime_type": mime_type, "data": base64.b64encode(data).decode("ascii")}
        for name, mime_type, data in attachments or ()
    ]


def encode_op(conn: sqlite3.Connection, kind: str, payload: Any) -> Optional[str]:
    """One stored operation as outbox text (the ``OutboxEncoder`` a ledger passes to the store)."""
    if kind == "run_create":
        op: dict[str, Any] = {
            "kind": kind,
            "project": payload["project"],
            "row": {k: v for k, v in payload["row"].items() if v is not None and k in _RUN_ALLOWED},
        }
    elif kind == "run_update":
        op = {"kind": kind, "row": {k: v for k, v in payload["row"].items() if v is not None and k in _RUN_ALLOWED}}
    elif kind == "feedback":
        op = {"kind": kind, "row": {k: v for k, v in payload.items() if v is not None and k in _FEEDBACK_ALLOWED}}
        project_id = payload.get("project_id")
        if project_id:
            found = conn.execute("SELECT name FROM projects WHERE id = ?", (project_id,)).fetchone()
            op["project"] = found[0] if found is not None else None
        return _dumps(op)
    else:
        return None
    attachments = _encode_attachments(payload.get("attachments"))
    if attachments:
        op["attachments"] = attachments
    return _dumps(op)


def encode_stored_run(row: dict, project: str, attachments: list[tuple[str, str, bytes]]) -> str:
    """A run already in a database, as a ``run_create`` operation (used by ``langtrail push --all``)."""
    op: dict[str, Any] = {
        "kind": "run_create",
        "project": project,
        "row": {k: row[k] for k in RUN_COLUMNS if k in _RUN_ALLOWED and row.get(k) is not None},
    }
    encoded = _encode_attachments(attachments)
    if encoded:
        op["attachments"] = encoded
    return _dumps(op)


def encode_stored_feedback(row: dict, project: Optional[str]) -> str:
    """Feedback already in a database, as a ``feedback`` operation."""
    op: dict[str, Any] = {
        "kind": "feedback",
        "row": {k: row[k] for k in FEEDBACK_COLUMNS if k in _FEEDBACK_ALLOWED and row.get(k) is not None},
    }
    if project is not None:
        op["project"] = project
    return _dumps(op)


def build_body(client: dict, ops: list[str]) -> bytes:
    """A request body from operations that are already encoded."""
    return ('{"v":%d,"client":%s,"ops":[%s]}' % (WIRE_VERSION, _dumps(client), ",".join(ops))).encode("ascii")


# ------------------------------------------------------------------ decoding
def _uuid(value: Any, where: str) -> str:
    if not isinstance(value, str):
        raise WireError(f"{where} must be a UUID string")
    try:
        return str(uuid.UUID(value))
    except ValueError:
        raise WireError(f"{where} is not a UUID") from None


def _time(value: Any, where: str) -> str:
    if not isinstance(value, str):
        raise WireError(f"{where} must be an ISO timestamp string")
    try:
        parsed = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        raise WireError(f"{where} is not an ISO timestamp") from None
    return iso(parsed)  # type: ignore[return-value]


def _json_text(value: Any, where: str, expect: Optional[type] = None) -> Any:
    """Check that a column holding JSON text really does; return the parsed value."""
    if not isinstance(value, str):
        raise WireError(f"{where} must be JSON text")
    try:
        parsed = json.loads(value)
    except ValueError:
        raise WireError(f"{where} is not valid JSON") from None
    if expect is not None and not isinstance(parsed, expect):
        raise WireError(f"{where} must be a JSON {'object' if expect is dict else 'array'}")
    return parsed


def _name(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value or len(value) > MAX_NAME:
        raise WireError(f"{where} must be a string of 1 to {MAX_NAME} characters")
    return value


def _decode_run_row(raw: Any, *, is_create: bool) -> dict:
    if not isinstance(raw, dict):
        raise WireError("row must be an object")
    unknown = set(raw) - _RUN_ALLOWED
    if unknown:
        raise WireError(f"row has unknown columns: {', '.join(sorted(map(str, unknown)))}")
    row: dict[str, Any] = {}
    for key, value in raw.items():
        if value is None:
            continue
        where = f"row.{key}"
        if key in _RUN_UUIDS:
            row[key] = _uuid(value, where)
        elif key in _RUN_TIMES:
            row[key] = _time(value, where)
        elif key in _RUN_INTS:
            if isinstance(value, bool) or not isinstance(value, int):
                raise WireError(f"{where} must be an integer")
            row[key] = value
        elif key in _RUN_JSON:
            expect = dict if key == "extra" else list if key == "tags" else None
            _json_text(value, where, expect)
            row[key] = value
        else:  # name, kind, error, order_key, provider, model
            if not isinstance(value, str):
                raise WireError(f"{where} must be a string")
            row[key] = value
    if "id" not in row:
        raise WireError("row.id is required")
    if is_create:
        for required in ("trace_id", "order_key", "start_time"):
            if required not in row:
                raise WireError(f"row.{required} is required for run_create")
    return row


def _decode_feedback_row(raw: Any) -> dict:
    if not isinstance(raw, dict):
        raise WireError("row must be an object")
    unknown = set(raw) - _FEEDBACK_ALLOWED
    if unknown:
        raise WireError(f"row has unknown columns: {', '.join(sorted(map(str, unknown)))}")
    row: dict[str, Any] = {}
    for key, value in raw.items():
        if value is None:
            continue
        where = f"row.{key}"
        if key in _FEEDBACK_UUIDS:
            row[key] = _uuid(value, where)
        elif key in _FEEDBACK_TIMES:
            row[key] = _time(value, where)
        elif key in _FEEDBACK_JSON:
            _json_text(value, where)
            row[key] = value
        elif key == "score":
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise WireError(f"{where} must be a number")
            row[key] = float(value)
        elif key == "error":
            if value not in (0, 1) or isinstance(value, bool):
                raise WireError(f"{where} must be 0 or 1")
            row[key] = int(value)
        else:  # key, comment, source_type
            if not isinstance(value, str):
                raise WireError(f"{where} must be a string")
            row[key] = value
    if "id" not in row:
        raise WireError("row.id is required")
    if not row.get("key"):
        raise WireError("row.key is required")
    row.setdefault("error", 0)
    return row


def _decode_attachments(raw: Any) -> list[tuple[str, str, bytes]]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise WireError("attachments must be an array")
    out = []
    for item in raw:
        if not isinstance(item, dict):
            raise WireError("each attachment must be an object")
        name = _name(item.get("name"), "attachment.name")
        if "." in name:
            raise WireError("attachment.name may not contain '.'")
        mime_type = item.get("mime_type")
        if not isinstance(mime_type, str):
            raise WireError("attachment.mime_type must be a string")
        data = item.get("data")
        if not isinstance(data, str):
            raise WireError("attachment.data must be base64 text")
        try:
            out.append((name, mime_type, base64.b64decode(data, validate=True)))
        except (binascii.Error, ValueError):
            raise WireError("attachment.data is not valid base64") from None
    return out


def decode_op(raw: Any) -> tuple[str, dict]:
    """Check one operation and return it in the shape ``Store.write_batch`` takes.

    For feedback the result carries the project *name* under ``"project"``; the
    collector turns it into its own project id before writing.
    """
    if not isinstance(raw, dict):
        raise WireError("operation must be an object")
    kind = raw.get("kind")
    if kind not in OP_KINDS:
        raise WireError(f"unknown operation kind {kind!r}")
    extra_keys = set(raw) - {"kind", "project", "row", "attachments"}
    if extra_keys:
        raise WireError(f"operation has unknown keys: {', '.join(sorted(map(str, extra_keys)))}")
    if kind == "feedback":
        if raw.get("attachments"):
            raise WireError("feedback cannot carry attachments")
        project = raw.get("project")
        return kind, {
            "row": _decode_feedback_row(raw.get("row")),
            "project": None if project is None else _name(project, "project"),
        }
    payload: dict[str, Any] = {
        "row": _decode_run_row(raw.get("row"), is_create=kind == "run_create"),
        "attachments": _decode_attachments(raw.get("attachments")),
    }
    if kind == "run_create":
        payload["project"] = _name(raw.get("project"), "project")
    elif raw.get("project") is not None:
        raise WireError("run_update cannot carry a project")
    return kind, payload


def decode_body(data: Any) -> tuple[dict, list]:
    """Check a request body. Returns ``(client, ops)``; raises ``WireError`` if the envelope is wrong."""
    if not isinstance(data, dict):
        raise WireError("body must be a JSON object")
    if data.get("v") != WIRE_VERSION:
        raise WireError(f"unsupported format version {data.get('v')!r}; this collector accepts {WIRE_VERSION}")
    ops = data.get("ops")
    if not isinstance(ops, list):
        raise WireError("ops must be an array")
    if len(ops) > MAX_OPS:
        raise WireError(f"too many operations in one request ({len(ops)}; the limit is {MAX_OPS})")
    client = data.get("client") or {}
    if not isinstance(client, dict):
        raise WireError("client must be an object")
    clean = {}
    for key in ("host", "sdk_version"):
        value = client.get(key)
        if isinstance(value, str) and value:
            clean[key] = value[:255]
    return clean, ops

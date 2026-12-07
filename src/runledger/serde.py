# Copyright 2026 Chris Lindeman
# SPDX-License-Identifier: Apache-2.0

"""JSON serialization rules for stored run data.

Rules: sets and tuples become lists, pydantic models use
``model_dump(mode="json", exclude_none=True)``, bytes become base64, datetimes
become ISO strings, exceptions become ``{"error", "message"}`` and anything
unknown becomes ``str``. Only the standard library is used.
"""

from __future__ import annotations

import base64
import collections
import dataclasses
import datetime as dt
import decimal
import enum
import ipaddress
import json
import math
import pathlib
import re
import uuid
from typing import Any

_MAX_DEPTH = 64


def _is_namedtuple(obj: Any) -> bool:
    return isinstance(obj, tuple) and hasattr(obj, "_asdict") and hasattr(obj, "_fields")


def _key(k: Any) -> str:
    if isinstance(k, str):
        return k
    if isinstance(k, (bool, int, float)) or k is None:
        return json.dumps(k)
    if isinstance(k, uuid.UUID):
        return str(k)
    if isinstance(k, enum.Enum):
        return str(k.value)
    return str(k)


def to_jsonable(obj: Any, _depth: int = 0, _seen: set[int] | None = None) -> Any:
    """Convert ``obj`` into plain JSON types."""
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, int) and not isinstance(obj, enum.Enum):
        return obj
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return str(obj)
        return obj
    if _depth > _MAX_DEPTH:
        return repr(obj)[:1000]
    if _seen is None:
        _seen = set()
    container = isinstance(obj, (dict, list, tuple, set, frozenset, collections.deque))
    if container:
        if id(obj) in _seen:
            return "[circular reference]"
        _seen = _seen | {id(obj)}
    nxt = _depth + 1
    if isinstance(obj, dict):
        return {_key(k): to_jsonable(v, nxt, _seen) for k, v in obj.items()}
    if _is_namedtuple(obj):
        return to_jsonable(obj._asdict(), nxt, _seen)
    if isinstance(obj, (list, tuple, set, frozenset, collections.deque)):
        return [to_jsonable(v, nxt, _seen) for v in obj]
    if isinstance(obj, enum.Enum):
        return to_jsonable(obj.value, nxt, _seen)
    if isinstance(obj, (dt.datetime, dt.date, dt.time)):
        return obj.isoformat()
    if isinstance(obj, uuid.UUID):
        return str(obj)
    if isinstance(obj, BaseException):
        return {"error": type(obj).__name__, "message": str(obj)}
    if isinstance(obj, dt.timezone):
        return obj.tzname(None)
    if isinstance(obj, dt.tzinfo):
        return obj.tzname(None)
    if isinstance(obj, dt.timedelta):
        return obj.total_seconds()
    if isinstance(obj, decimal.Decimal):
        if obj.as_tuple().exponent >= 0:
            return int(obj)
        return float(obj)
    if isinstance(
        obj,
        (
            ipaddress.IPv4Address,
            ipaddress.IPv6Address,
            ipaddress.IPv4Interface,
            ipaddress.IPv6Interface,
            ipaddress.IPv4Network,
            ipaddress.IPv6Network,
            pathlib.PurePath,
        ),
    ):
        return str(obj)
    if isinstance(obj, re.Pattern):
        return obj.pattern
    if isinstance(obj, (bytes, bytearray, memoryview)):
        return base64.b64encode(bytes(obj)).decode("ascii")
    if isinstance(obj, type):
        return repr(obj)
    for method, kwargs in (
        ("model_dump", {"exclude_none": True, "mode": "json"}),
        ("dict", {}),
        ("to_dict", {}),
    ):
        fn = getattr(obj, method, None)
        if callable(fn):
            try:
                result = fn(**kwargs)
            except Exception:
                continue
            if isinstance(result, dict):
                return to_jsonable(result, nxt, _seen | {id(obj)})
            return str(result)
    if dataclasses.is_dataclass(obj):
        if id(obj) in _seen:
            return "[circular reference]"
        return {
            f.name: to_jsonable(getattr(obj, f.name), nxt, _seen | {id(obj)})
            for f in dataclasses.fields(obj)
        }
    try:
        return str(obj)
    except Exception:
        return f"<unserializable {type(obj).__name__}>"


def dumps(obj: Any) -> str:
    """Serialize to a JSON string that is always valid UTF-8."""
    data = to_jsonable(obj)
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        # Lone surrogates: fall back to ASCII escapes, which are always encodable.
        text = json.dumps(data, ensure_ascii=True, separators=(",", ":"))
    return text


def dumps_or_none(obj: Any) -> str | None:
    if obj is None:
        return None
    return dumps(obj)


def loads(text: str | bytes | None) -> Any:
    if text is None:
        return None
    return json.loads(text)

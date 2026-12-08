# Copyright 2026 Chris Lindeman
# SPDX-License-Identifier: Apache-2.0

"""Shared helpers for provider wrappers: call lifecycle, usage, shaping."""

from __future__ import annotations

import json
import logging
from typing import Any, Optional

from lindeman_trace.capture import _NO_OUTPUT, _container_end, _setup_run
from lindeman_trace.run_node import utc_now

logger = logging.getLogger(__name__)

_SENTINEL_TYPES = {"NotGiven", "Omit", "_NotGiven", "NotGivenOr"}


def is_sentinel(value: Any) -> bool:
    return type(value).__name__ in _SENTINEL_TYPES


def clean_params(params: dict) -> dict:
    """Drop SDK ``NOT_GIVEN`` sentinels and ``None`` values."""
    return {k: v for k, v in params.items() if v is not None and not is_sentinel(v)}


def redact_binary(value: Any, _depth: int = 0) -> Any:
    """Replace raw bytes (images, documents) with a size placeholder."""
    if _depth > 40:
        return value
    if isinstance(value, (bytes, bytearray, memoryview)):
        return {"omitted_bytes": len(bytes(value))}
    if isinstance(value, dict):
        return {k: redact_binary(v, _depth + 1) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact_binary(v, _depth + 1) for v in value]
    return value


def to_dict(obj: Any) -> Any:
    """Plain-data view of SDK response objects (pydantic models, dicts, simple objects)."""
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, dict):
        return {k: to_dict(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_dict(v) for v in obj]
    dump = getattr(obj, "model_dump", None)
    if callable(dump) and not isinstance(obj, type):
        try:
            return to_dict(dump(mode="json"))
        except TypeError:
            return to_dict(dump())
    to_d = getattr(obj, "to_dict", None)
    if callable(to_d):
        return to_dict(to_d())
    if hasattr(obj, "__dict__"):
        return {k: to_dict(v) for k, v in vars(obj).items() if not k.startswith("_")}
    return obj


def num(value: Any) -> int:
    """Token counts: missing or ``None`` count as 0."""
    if value is None or isinstance(value, bool):
        return 0
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def make_usage(
    *,
    uncached_input: Any = 0,
    output: Any = 0,
    cache_read: Any = None,
    cache_creation: Any = None,
    reasoning: Any = None,
) -> dict:
    """UsageMetadata where ``input_tokens`` is the sum of all input token types.

    ``cache_read`` and ``cache_creation`` are kept separate.
    """
    read = num(cache_read)
    write = num(cache_creation)
    input_tokens = num(uncached_input) + read + write
    output_tokens = num(output)
    usage: dict[str, Any] = {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
    }
    details = {}
    if cache_read is not None:
        details["cache_read"] = read
    if cache_creation is not None:
        details["cache_creation"] = write
    if details:
        usage["input_token_details"] = details
    if reasoning is not None:
        usage["output_token_details"] = {"reasoning": num(reasoning)}
    return usage


def parse_json_maybe(text: str) -> Any:
    if text is None or text == "":
        return {}
    try:
        return json.loads(text)
    except (TypeError, ValueError):
        return text


def as_list(value: Any) -> Optional[list]:
    if value is None:
        return None
    if isinstance(value, str):
        return [value]
    return list(value)


def error_metadata(exc: BaseException) -> dict:
    """Provider error codes worth keeping (never credentials or headers)."""
    md: dict[str, Any] = {"error_type": type(exc).__name__}
    response = getattr(exc, "response", None)
    if isinstance(response, dict):  # botocore ClientError
        err = response.get("Error") or {}
        meta = response.get("ResponseMetadata") or {}
        if err.get("Code"):
            md["error_code"] = err["Code"]
        if meta.get("RequestId"):
            md["request_id"] = meta["RequestId"]
        if meta.get("HTTPStatusCode"):
            md["http_status"] = meta["HTTPStatusCode"]
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        md["http_status"] = status
    request_id = getattr(exc, "request_id", None)
    if isinstance(request_id, str):
        md["request_id"] = request_id
    return md


def text_block(text: str) -> dict:
    return {"type": "text", "text": text}


def canonical_message(
    content: list,
    *,
    stop_reason: Any = None,
    model: Any = None,
    id: Any = None,
    role: str = "assistant",
    **extra: Any,
) -> dict:
    msg = {"role": role, "content": content, "stop_reason": stop_reason, "model": model, "id": id}
    msg.update({k: v for k, v in extra.items() if v is not None})
    return msg



class LLMCall:
    """One traced provider call: start record now, end record later, exactly once."""

    def __init__(
        self,
        *,
        name: str,
        inputs: dict,
        metadata: dict,
        run_options: Optional[dict] = None,
        kind: str = "llm",
    ) -> None:
        extra = dict(run_options or {})
        self.ended = False
        md = {**(extra.get("metadata") or {}), **{k: v for k, v in metadata.items() if v is not None}}
        try:
            self.container = _setup_run(
                name=name,
                kind=kind,
                inputs=inputs,
                metadata=md,
                tags=extra.get("tags"),
                ledger=extra.get("ledger"),
                project=extra.get("project"),
                method="wrapper",
            )
        except Exception as exc:  # pragma: no cover - _setup_run already guards
            logger.warning("lindeman-trace: could not start run %r: %r", name, exc)
            self.container = None
        self.run = self.container.new_run if self.container is not None else None

    def add_metadata(self, metadata: dict) -> None:
        if self.run is not None:
            self.run.metadata.update({k: v for k, v in metadata.items() if v is not None})

    def token(self, text: Any) -> None:
        if self.run is not None and text:
            self.run.add_event({"name": "new_token", "time": utc_now().isoformat(), "kwargs": {"token": text}})

    def end(self, outputs: Any = _NO_OUTPUT, error: Optional[BaseException] = None) -> None:
        if self.ended or self.container is None:
            return
        self.ended = True
        try:
            if error is not None:
                self.add_metadata(error_metadata(error))
            if self.run is not None and isinstance(outputs, dict):
                usage = outputs.get("usage") or {}
                out_tokens = usage.get("output_tokens") if isinstance(usage, dict) else None
                if out_tokens and "tokens_per_second" not in self.run.metadata:
                    seconds = (utc_now() - self.run.start_time).total_seconds()
                    if seconds > 0:
                        self.run.metadata["tokens_per_second"] = round(out_tokens / seconds, 2)
        except Exception as exc:  # pragma: no cover - defensive
            logger.debug("lindeman-trace: end bookkeeping failed: %r", exc)
        _container_end(self.container, outputs=outputs, error=error)


def safe(fn: Any, *args: Any, default: Any = None) -> Any:
    """Run a shaping step; on failure log and return ``default``."""
    try:
        return fn(*args)
    except Exception as exc:
        logger.debug("lindeman-trace: shaping step %s failed: %r", getattr(fn, "__name__", fn), exc)
        return default



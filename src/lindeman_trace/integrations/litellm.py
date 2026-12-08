# Copyright 2026 Chris Lindeman
# SPDX-License-Identifier: Apache-2.0

"""``LindemanTraceCallback``: a LiteLLM ``CustomLogger`` that records calls locally.

Usage::

    import litellm
    from lindeman_trace.integrations.litellm import LindemanTraceCallback

    litellm.callbacks = [LindemanTraceCallback()]

For the LiteLLM proxy, point its config at the ready-made instance
``lindeman_trace.integrations.litellm.lindeman_trace_callback``.

The parent run is captured in ``log_pre_api_call`` (which LiteLLM calls in the
caller's context), so a call made inside ``@record`` code is recorded as a
child of that run even though LiteLLM runs success callbacks on other threads.
Calls already traced by ``wrap_litellm`` are skipped. ``litellm`` is imported
only when this module is imported; ``import lindeman_trace`` never imports it.
"""

from __future__ import annotations

import datetime as dt
import logging
import threading
from typing import Any, Optional

from lindeman_trace import config
from lindeman_trace.capture import format_error, current_context
from lindeman_trace.run_node import RunNode
from lindeman_trace.wrappers._common import redact_binary, safe, to_dict
from lindeman_trace.wrappers._litellm import (
    LITELLM_FLAG,
    RUN_NAMES,
    SHAPERS,
    litellm_usage,
    resolve_provider,
)
from lindeman_trace.wrappers._openai_compat import server_host

logger = logging.getLogger(__name__)

try:  # pragma: no cover - depends on litellm being installed
    from litellm.integrations.custom_logger import CustomLogger as _Base
except Exception:  # litellm not installed: still usable for tests and type checks
    _Base = object


def _utc(value: Any) -> Optional[dt.datetime]:
    if isinstance(value, dt.datetime):
        # LiteLLM passes naive local times; astimezone() treats naive as local.
        return value.astimezone(dt.timezone.utc)
    if isinstance(value, (int, float)):
        return dt.datetime.fromtimestamp(value, dt.timezone.utc)
    return None


def _kind(kwargs: dict, response: Any) -> str:
    call_type = str(kwargs.get("call_type") or "")
    if "embedding" in call_type:
        return "embedding"
    if "text_completion" in call_type:
        return "text"
    data = to_dict(response) if response is not None else {}
    if isinstance(data, dict) and data.get("object") == "list" and data.get("data"):
        return "embedding"
    return "chat"


class LindemanTraceCallback(_Base):  # type: ignore[misc, valid-type]
    """Records each LiteLLM call as an ``llm`` (or ``embedding``) run."""

    def __init__(
        self,
        *,
        project: Optional[str] = None,
        ledger: Any = None,
        tags: Optional[list] = None,
        metadata: Optional[dict] = None,
    ) -> None:
        if _Base is not object:
            super().__init__()
        self.project = project
        self.ledger = ledger
        self.tags = list(tags or [])
        self.metadata = dict(metadata or {})
        self._pending: dict[str, dict] = {}
        self._lock = threading.Lock()

    # ------------------------------------------------------------- context
    @staticmethod
    def _capture() -> dict:
        ctx = current_context()
        parent = ctx["parent"]
        skip = parent is not None and bool(parent.extra.get(LITELLM_FLAG))
        enabled = ctx["enabled"]
        if enabled is None:
            enabled = True if parent is not None else config.tracing_env_enabled()
        return {
            "parent": parent,
            "project": ctx["project"],
            "tags": ctx["tags"],
            "metadata": ctx["metadata"],
            "ledger": ctx["ledger"],
            "enabled": enabled,
            "skip": skip,
        }

    def log_pre_api_call(self, model: Any, messages: Any, kwargs: dict) -> None:
        call_id = (kwargs or {}).get("litellm_call_id")
        if call_id:
            with self._lock:
                self._pending[str(call_id)] = self._capture()

    def _take(self, kwargs: dict) -> dict:
        call_id = (kwargs or {}).get("litellm_call_id")
        with self._lock:
            captured = self._pending.pop(str(call_id), None) if call_id else None
        return captured or self._capture()

    # -------------------------------------------------------------- events
    def log_success_event(self, kwargs: dict, response_obj: Any, start_time: Any, end_time: Any) -> None:
        self._record(kwargs, response_obj, start_time, end_time, None)

    def log_failure_event(self, kwargs: dict, response_obj: Any, start_time: Any, end_time: Any) -> None:
        error = (kwargs or {}).get("exception") or (kwargs or {}).get("traceback_exception") or "LiteLLM call failed"
        self._record(kwargs, response_obj, start_time, end_time, error)

    async def async_log_success_event(self, kwargs: dict, response_obj: Any, start_time: Any, end_time: Any) -> None:
        self.log_success_event(kwargs, response_obj, start_time, end_time)

    async def async_log_failure_event(self, kwargs: dict, response_obj: Any, start_time: Any, end_time: Any) -> None:
        self.log_failure_event(kwargs, response_obj, start_time, end_time)

    def log_stream_event(self, kwargs: dict, response_obj: Any, start_time: Any, end_time: Any) -> None:
        """Per-chunk events are not recorded; the end of a stream arrives as a success event."""

    async def async_log_stream_event(self, kwargs: dict, response_obj: Any, start_time: Any, end_time: Any) -> None:
        return None

    # --------------------------------------------------------------- record
    def _record(self, kwargs: dict, response_obj: Any, start_time: Any, end_time: Any, error: Any) -> None:
        try:
            self._record_inner(kwargs or {}, response_obj, start_time, end_time, error)
        except Exception as exc:  # never break the caller's LLM call
            logger.warning("lindeman-trace: LiteLLM callback failed: %r", exc)

    def _record_inner(self, kwargs: dict, response_obj: Any, start_time: Any, end_time: Any, error: Any) -> None:
        captured = self._take(kwargs)
        if captured["skip"] or not captured["enabled"]:
            return
        response = kwargs.get("complete_streaming_response") or response_obj
        slo = kwargs.get("standard_logging_object") or {}
        litellm_params = kwargs.get("litellm_params") or {}
        requested = kwargs.get("model") or slo.get("model")
        hidden = dict(slo.get("hidden_params") or {})
        hidden.setdefault("custom_llm_provider", kwargs.get("custom_llm_provider") or slo.get("custom_llm_provider"))
        provider, raw, resolved = resolve_provider(requested, hidden)
        if raw is None and hidden.get("custom_llm_provider"):
            raw = hidden["custom_llm_provider"]
            provider = provider if provider != "litellm" else raw
        kind = _kind(kwargs, response)
        md: dict[str, Any] = {
            **(captured["metadata"] or {}),
            **self.metadata,
            "method": "litellm_callback",
            "provider": provider,
            "litellm_provider": raw,
            "model": resolved,
            "model_type": {"chat": "chat", "text": "llm"}.get(kind, "embedding"),
            "litellm_requested_model": requested,
            "litellm_model_group": slo.get("model_group"),
            "server_host": server_host(litellm_params.get("api_base") or slo.get("api_base")),
            "temperature": (kwargs.get("optional_params") or {}).get("temperature"),
            "max_tokens": (kwargs.get("optional_params") or {}).get("max_tokens"),
            "litellm_call_id": kwargs.get("litellm_call_id"),
        }
        md = {k: v for k, v in md.items() if v is not None}
        inputs: dict[str, Any] = {}
        if kwargs.get("messages") is not None:
            inputs["messages"] = to_dict(kwargs.get("messages"))
        if kwargs.get("input") is not None:
            inputs["input"] = to_dict(kwargs.get("input"))
        inputs.update({k: v for k, v in (kwargs.get("optional_params") or {}).items() if v is not None})
        inputs["model"] = requested
        inputs = redact_binary(to_dict(inputs))

        outputs = None
        if response is not None and error is None:
            outputs = safe(SHAPERS[kind], response, default=None) or {"output": to_dict(response)}
            usage = litellm_usage((to_dict(response) or {}).get("usage")) if not isinstance(response, str) else None
            if usage is not None:
                outputs["usage"] = usage
        start = _utc(start_time) or dt.datetime.now(dt.timezone.utc)
        end = _utc(end_time) or dt.datetime.now(dt.timezone.utc)
        tags = list(captured["tags"] or []) + self.tags
        name = RUN_NAMES[kind]
        run_kind = "embedding" if kind == "embedding" else "llm"
        parent: Optional[RunNode] = captured["parent"]
        ledger = self.ledger or captured["ledger"]
        if parent is not None:
            run = parent.child(
                name=name, kind=run_kind, inputs=inputs, start_time=start, end_time=end, tags=tags, extra={"metadata": md}
            )
            if ledger is not None:
                run.ledger = ledger
        else:
            run = RunNode(
                name=name,
                kind=run_kind,
                inputs=inputs,
                start_time=start,
                end_time=end,
                tags=tags,
                extra={"metadata": md},
                project=self.project or captured["project"] or config.default_project(),
                ledger=ledger,
            )
        if outputs is not None:
            run.outputs = outputs
            if outputs.get("usage") is not None:
                run.metadata["usage"] = outputs["usage"]
            seconds = (end - start).total_seconds()
            out_tokens = (outputs.get("usage") or {}).get("output_tokens")
            if out_tokens and seconds > 0:
                run.metadata["tokens_per_second"] = round(out_tokens / seconds, 2)
        if error is not None:
            run.error = format_error(error) if isinstance(error, BaseException) else str(error)
            if isinstance(error, BaseException):
                run.metadata["error_type"] = type(error).__name__
        if captured["enabled"] is True:
            run.start_record()


lindeman_trace_callback = LindemanTraceCallback()

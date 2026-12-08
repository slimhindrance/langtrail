# Copyright 2026 Chris Lindeman
# SPDX-License-Identifier: Apache-2.0

"""LangChain integration: ``LindemanTracer`` and ``tracing()``.

Every LangChain step (chain, llm/chat model, tool, retriever, prompt, parser)
is written to lindeman-trace's local SQLite store with the same ids, ``trace_id``,
``parent_id`` and ``order_key`` scheme as ``@record`` runs. LangChain's own
run fields (``dotted_order``, ``parent_run_id``, ``run_type``, ``ls_*``
metadata) are mapped to lindeman-trace's names on the way in.

Nesting works both ways:

* a LangChain call made inside a ``@record`` function becomes a child of
  that run (the root LangChain run is re-parented when it starts);
* a ``@record`` function called inside a LangChain runnable nests under the
  LangChain run (a parent hook reads LangChain's current runnable config).

``langchain_core`` is imported when this module is imported, never by
``import lindeman_trace``. Nothing here makes network calls. If LangChain's own
tracing is switched on in the environment (``LANGSMITH_TRACING`` and similar),
LangChain itself will additionally send traces off this machine; the tracer
warns about that when it is created.
"""

from __future__ import annotations

import contextlib
import contextvars
import logging
import os
import warnings
from typing import Any, Iterator, Optional

from langchain_core.tracers.base import BaseTracer
from langchain_core.tracers.context import register_configure_hook

from lindeman_trace import config
from lindeman_trace.capture import current_context, register_parent_hook
from lindeman_trace.run_node import RunNode, order_key_segment
from lindeman_trace.wrappers._bedrock_formats import openai_usage
from lindeman_trace.wrappers._common import canonical_message, text_block, to_dict

logger = logging.getLogger(__name__)

_REMOTE_ENV_VARS = ("LANGSMITH_TRACING", "LANGSMITH_TRACING_V2", "LANGCHAIN_TRACING_V2", "LANGCHAIN_TRACING")

# LangChain's metadata keys -> lindeman-trace's. Other ``ls_*`` keys lose the prefix.
_LANGCHAIN_METADATA_KEYS = {"ls_model_name": "model"}

_ROLE_BY_TYPE = {"human": "user", "ai": "assistant", "system": "system", "tool": "tool", "function": "function", "chat": "user"}


def remote_tracing_env() -> list[str]:
    """Environment variables that make LangChain send traces to its hosted tracing service."""
    return [name for name in _REMOTE_ENV_VARS if os.environ.get(name, "").strip().lower() == "true"]


def _metadata(metadata: dict) -> dict:
    """LangChain run metadata with its ``ls_*`` keys renamed to lindeman-trace's keys."""
    out: dict = {}
    for key, value in metadata.items():
        if isinstance(key, str) and key.startswith("ls_"):
            key = _LANGCHAIN_METADATA_KEYS.get(key, key[3:])
        out[key] = value
    return out


def _message_dict(message: Any) -> Any:
    """LangChain message (object or serialized ``lc`` dict) -> ``{"role", "content", ...}``."""
    data = to_dict(message)
    if not isinstance(data, dict):
        return data
    if data.get("lc") == 1 and isinstance(data.get("kwargs"), dict):
        kwargs = dict(data["kwargs"])
        kind = kwargs.get("type") or str((data.get("id") or ["", "message"])[-1]).replace("MessageChunk", "").replace("Message", "").lower()
    else:
        kwargs = dict(data)
        kind = kwargs.get("type", "")
    out: dict[str, Any] = {"role": kwargs.get("role") or _ROLE_BY_TYPE.get(str(kind).lower(), str(kind).lower() or "message")}
    out["content"] = kwargs.get("content")
    for key in ("tool_calls", "tool_call_id", "name"):
        if kwargs.get(key):
            out[key] = kwargs[key]
    return out


def _llm_inputs(inputs: dict) -> dict:
    messages = inputs.get("messages")
    if isinstance(messages, list) and messages and isinstance(messages[0], list):
        converted = [[_message_dict(m) for m in batch] for batch in messages]
        result = {k: v for k, v in inputs.items() if k != "messages"}
        result["messages"] = converted[0] if len(converted) == 1 else converted
        return result
    return inputs


def _usage_from_outputs(outputs: dict) -> Optional[dict]:
    generations = outputs.get("generations") or []
    for batch in generations:
        for gen in batch or []:
            message = (gen or {}).get("message") or {}
            if isinstance(message, dict):
                kwargs = message.get("kwargs") if message.get("lc") == 1 else message
                usage = (kwargs or {}).get("usage_metadata")
                if isinstance(usage, dict) and usage:
                    return dict(usage)
            info = (gen or {}).get("generation_info") or {}
            for key in ("usage", "token_usage"):
                if isinstance(info.get(key), dict):
                    return openai_usage(info[key])
    llm_output = outputs.get("llm_output") or {}
    for key in ("token_usage", "usage"):
        if isinstance(llm_output.get(key), dict):
            return openai_usage(llm_output[key])
    return None


def _llm_message(outputs: dict) -> Optional[dict]:
    generations = outputs.get("generations") or []
    if not generations or not generations[0]:
        return None
    gen = generations[0][0] or {}
    message = gen.get("message")
    if message is None:
        return canonical_message([text_block(gen.get("text") or "")])
    msg = _message_dict(message)
    content: list = []
    body = msg.get("content")
    if isinstance(body, str):
        if body:
            content.append(text_block(body))
    elif isinstance(body, list):
        content += [b if isinstance(b, dict) else text_block(str(b)) for b in body]
    for call in msg.get("tool_calls") or []:
        content.append({"type": "tool_use", "id": call.get("id"), "name": call.get("name"), "input": call.get("args")})
    raw = message.get("kwargs", message) if isinstance(message, dict) else {}
    meta = (raw or {}).get("response_metadata") or {}
    return canonical_message(
        content or [text_block("")],
        stop_reason=meta.get("stop_reason") or meta.get("finish_reason") or meta.get("stopReason") or meta.get("done_reason"),
        model=meta.get("model_name") or meta.get("model") or meta.get("model_id"),
        id=(raw or {}).get("id"),
    )


class LindemanTracer(BaseTracer):
    """A LangChain tracer that writes to lindeman-trace's local store only."""

    name: str = "lindeman_trace_tracer"
    run_inline: bool = True

    def __init__(
        self,
        *,
        project: Optional[str] = None,
        ledger: Any = None,
        tags: Optional[list] = None,
        metadata: Optional[dict] = None,
        **kwargs: Any,
    ) -> None:
        # "original+chat" records chat models with their message lists (as LangChainTracer does).
        kwargs.setdefault("_schema_format", "original+chat")
        super().__init__(**kwargs)
        self.project = project
        self._ledger = ledger
        self.extra_tags = list(tags or [])
        self.extra_metadata = dict(metadata or {})
        self._projects: dict[str, str] = {}
        self._ledgers: dict[str, Any] = {}
        self._skip: set[str] = set()
        remote = remote_tracing_env()
        if remote:
            warnings.warn(
                f"{', '.join(remote)}=true is set: LangChain will ALSO send these traces off this machine to its hosted tracing service. "
                "lindeman-trace only writes locally. To keep traces on this machine, unset those variables "
                "(or set them to false) before importing LangChain.",
                RuntimeWarning,
                stacklevel=2,
            )

    # ------------------------------------------------------------- helpers
    def _ledger_for(self, run_id: str) -> Any:
        ledger = self._ledgers.get(run_id) or self._ledger
        if ledger is None:
            from lindeman_trace.ledger import default_ledger

            ledger = default_ledger()
        return ledger

    def _start_trace(self, run: Any) -> None:
        ctx = current_context()
        external_parent: Optional[RunNode] = None
        if not run.parent_run_id:
            from lindeman_trace.capture import _deepest_parent

            external_parent = _deepest_parent(ctx["parent"])
        # Let LangChain compute ids and ordering against its own run map first.
        super(BaseTracer, self)._start_trace(run)
        rid = str(run.id)
        if external_parent is not None:
            run.parent_run_id = external_parent.id
            run.trace_id = external_parent.trace_id
            run.dotted_order = f"{external_parent.order_key}.{order_key_segment(run.start_time, run.id)}"
            self.order_map[run.id] = (run.trace_id, run.dotted_order)
            self._projects[rid] = self.project or ctx["project"] or external_parent.project
            self._ledgers[rid] = self._ledger or ctx["ledger"] or external_parent.ledger
        elif run.parent_run_id and str(run.parent_run_id) in self._projects:
            parent_key = str(run.parent_run_id)
            self._projects[rid] = self._projects[parent_key]
            if parent_key in self._ledgers:
                self._ledgers[rid] = self._ledgers[parent_key]
            if parent_key in self._skip:
                self._skip.add(rid)
        else:
            self._projects[rid] = self.project or ctx["project"] or config.default_project()
            if ctx["ledger"] is not None:
                self._ledgers[rid] = ctx["ledger"]
        if ctx["enabled"] is False:
            self._skip.add(rid)
        self._on_run_create(run)

    def _record(self, run: Any, *, create: bool) -> None:
        rid = str(run.id)
        if rid in self._skip:
            return
        extra = dict(to_dict(run.extra) or {})
        metadata = {**_metadata(extra.get("metadata") or {}), **self.extra_metadata}
        metadata.setdefault("method", "langchain")
        inputs = to_dict(run.inputs) or {}
        outputs = to_dict(run.outputs) if run.outputs is not None else None
        kind = "llm" if run.run_type in ("llm", "chat_model") else run.run_type
        if kind == "llm":
            inputs = _llm_inputs(inputs)
            if isinstance(outputs, dict):
                usage = _usage_from_outputs(outputs)
                if usage:
                    metadata["usage"] = usage
                    outputs["usage"] = usage
                message = _llm_message(outputs)
                if message is not None:
                    outputs["message"] = message
        extra["metadata"] = metadata
        tags = list(run.tags or []) + self.extra_tags
        fields = {
            "name": run.name,
            "inputs": inputs,
            "outputs": outputs,
            "error": run.error,
            "events": to_dict(run.events or []),
            "tags": tags,
            "extra": extra,
            "end_time": run.end_time,
            "trace_id": run.trace_id,
            "order_key": run.dotted_order,
            "parent_id": run.parent_run_id,
            "example_id": getattr(run, "reference_example_id", None),
        }
        ledger = self._ledger_for(rid)
        try:
            if create:
                ledger.create_run(
                    kind=kind,
                    id=run.id,
                    start_time=run.start_time,
                    spec={"name": run.name},
                    project=self._projects.get(rid),
                    **fields,
                )
            else:
                ledger.update_run(run.id, **fields)
        except Exception as exc:  # never break the user's chain
            logger.warning("lindeman-trace: could not record LangChain run %s: %r", run.name, exc)

    # ---------------------------------------------------- BaseTracer hooks
    def _on_run_create(self, run: Any) -> None:
        self._record(run, create=True)

    def _on_run_update(self, run: Any) -> None:
        self._record(run, create=False)
        rid = str(run.id)
        self._projects.pop(rid, None)
        self._ledgers.pop(rid, None)
        self._skip.discard(rid)

    def _persist_run(self, run: Any) -> None:
        """Writes already happened in ``_on_run_create`` / ``_on_run_update``."""

    def lindeman_trace_parent(self, run_id: Any) -> Optional[RunNode]:
        """A placeholder RunNode for a LangChain run still in progress (used for nesting)."""
        run = self.run_map.get(str(run_id))
        if run is None or not getattr(run, "dotted_order", None) or str(run.id) in self._skip:
            return None
        rid = str(run.id)
        return RunNode.from_order_key(
            run.dotted_order,
            name=run.name,
            project=self._projects.get(rid) or config.default_project(),
            ledger=self._ledgers.get(rid) or self._ledger,
        )


# ------------------------------------------------ @record inside LangChain
def _langchain_parent() -> Optional[RunNode]:
    from langchain_core.runnables.config import var_child_runnable_config

    cfg = var_child_runnable_config.get()
    if not cfg:
        return None
    callbacks = cfg.get("callbacks")
    parent_id = getattr(callbacks, "parent_run_id", None)
    if parent_id is None:
        return None
    handlers = list(getattr(callbacks, "handlers", []) or []) + list(getattr(callbacks, "inheritable_handlers", []) or [])
    for handler in handlers:
        if isinstance(handler, LindemanTracer):
            parent = handler.lindeman_trace_parent(parent_id)
            if parent is not None:
                return parent
    return None


register_parent_hook(_langchain_parent)

# ------------------------------------------------------------- tracing()
_tracer_var: contextvars.ContextVar[Optional[LindemanTracer]] = contextvars.ContextVar(
    "lindeman_trace_langchain_tracer", default=None
)
register_configure_hook(_tracer_var, True)


@contextlib.contextmanager
def tracing(
    *,
    project: Optional[str] = None,
    ledger: Any = None,
    tags: Optional[list] = None,
    metadata: Optional[dict] = None,
) -> Iterator[LindemanTracer]:
    """Attach a :class:`LindemanTracer` to every LangChain call inside the block."""
    tracer = LindemanTracer(project=project, ledger=ledger, tags=tags, metadata=metadata)
    token = _tracer_var.set(tracer)
    try:
        yield tracer
    finally:
        _tracer_var.reset(token)


__all__ = ["LindemanTracer", "remote_tracing_env", "tracing"]

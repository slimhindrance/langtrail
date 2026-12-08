# Copyright 2026 Chris Lindeman
# SPDX-License-Identifier: Apache-2.0

"""``wrap_anthropic``: trace ``messages.create`` (incl. ``stream=True``) on Anthropic clients.

Works for ``Anthropic``, ``AsyncAnthropic`` and ``AnthropicBedrock`` /
``AsyncAnthropicBedrock`` (the latter recorded with
``provider="amazon_bedrock"``). ``beta.messages.create`` is traced when
present. ``messages.stream(...)`` helpers are not traced.
"""

from __future__ import annotations

import functools
import inspect
from typing import Any, Callable, Optional

from lindeman_trace.capture import RecordedAsyncStream, RecordedStream
from lindeman_trace.wrappers._anthropic_format import (
    AnthropicAccumulator,
    anthropic_inputs,
    anthropic_params,
    anthropic_outputs,
)
from lindeman_trace.wrappers._bedrock_formats import model_base
from lindeman_trace.wrappers._common import LLMCall, clean_params, safe, to_dict


def _provider(client: Any) -> tuple[str, str, dict]:
    if "bedrock" in type(client).__name__.lower():
        region = getattr(client, "aws_region", None)
        return "amazon_bedrock", "anthropic_bedrock.messages", {"bedrock_region": region}
    return "anthropic", "anthropic.messages", {}


def _make_create(original: Callable, provider: str, name: str, extra_md: dict, run_options: Optional[dict]) -> Callable:
    def start(kwargs: dict) -> tuple[LLMCall, bool, Any]:
        params = clean_params(kwargs)
        md = {"provider": provider, "model_type": "chat", **anthropic_params(params), **extra_md}
        if provider == "amazon_bedrock":
            md["model_base"] = model_base(params.get("model"))
        inputs = safe(anthropic_inputs, params, default=None) or to_dict(params)
        return LLMCall(name=name, inputs=inputs, metadata=md, run_options=run_options), bool(params.get("stream")), params.get("model")

    def proxy(call: LLMCall, stream: Any, model: Any) -> Any:
        acc = AnthropicAccumulator()

        def on_item(event: Any) -> None:
            call.token(acc.add(event))

        def on_finish(error: Optional[BaseException]) -> None:
            outputs = safe(acc.result, model, default=None)
            if outputs is not None:
                call.add_metadata({"stop_reason": (outputs.get("message") or {}).get("stop_reason")})
            call.end(outputs=outputs if outputs is not None else {"output": None}, error=error)

        if hasattr(stream, "__aiter__") and not hasattr(stream, "__next__"):
            return RecordedAsyncStream(stream, on_item, on_finish)
        return RecordedStream(stream, on_item, on_finish)

    def finish(call: LLMCall, message: Any, model: Any) -> None:
        outputs = safe(anthropic_outputs, message, model, default=None)
        if outputs is not None:
            call.add_metadata({"stop_reason": (outputs.get("message") or {}).get("stop_reason")})
        call.end(outputs=outputs if outputs is not None else {"output": to_dict(message)})

    if inspect.iscoroutinefunction(original) or inspect.iscoroutinefunction(getattr(original, "__wrapped__", None)):

        @functools.wraps(original)
        async def acreate(*args: Any, **kwargs: Any) -> Any:
            call, streaming, model = start(kwargs)
            try:
                result = await original(*args, **kwargs)
            except BaseException as exc:
                call.end(error=exc)
                raise
            if streaming:
                return proxy(call, result, model)
            finish(call, result, model)
            return result

        return acreate

    @functools.wraps(original)
    def create(*args: Any, **kwargs: Any) -> Any:
        call, streaming, model = start(kwargs)
        try:
            result = original(*args, **kwargs)
        except BaseException as exc:
            call.end(error=exc)
            raise
        if streaming:
            return proxy(call, result, model)
        finish(call, result, model)
        return result

    return create


def wrap_anthropic(client: Any, *, run_options: Optional[dict] = None) -> Any:
    """Trace ``client.messages.create`` (and ``client.beta.messages.create`` if present) in place."""
    provider, name, extra_md = _provider(client)
    resources = [getattr(client, "messages", None)]
    beta = getattr(client, "beta", None)
    if beta is not None:
        resources.append(getattr(beta, "messages", None))
    for resource in resources:
        if resource is None or getattr(resource, "_lindeman_trace_wrapped", False):
            continue
        original = getattr(resource, "create", None)
        if callable(original):
            resource.create = _make_create(original, provider, name, extra_md, run_options)
            try:
                resource._lindeman_trace_wrapped = True
            except AttributeError:  # pragma: no cover
                pass
    return client

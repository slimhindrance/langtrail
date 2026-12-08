# Copyright 2026 Chris Lindeman
# SPDX-License-Identifier: Apache-2.0

"""``wrap_litellm``: trace ``litellm`` module functions or a ``litellm.Router``.

Recorded: ``completion``, ``acompletion``, ``text_completion``,
``atext_completion``, ``embedding``, ``aembedding`` (whichever exist).
``stream=True`` results are proxied and reduced into one final message.
``provider`` comes from the model's ``provider/`` prefix (or LiteLLM's
``custom_llm_provider``), with ``bedrock`` -> ``amazon_bedrock`` and
``hosted_vllm`` -> ``vllm`` so totals line up with the other wrappers.
Cost is never recorded: every model here is assumed to be local or flat-rate.
"""

from __future__ import annotations

import asyncio
import functools
import inspect
from typing import Any, Callable, Optional

from lindeman_trace.capture import RecordedAsyncStream, RecordedStream
from lindeman_trace.wrappers._common import (
    LLMCall,
    as_list,
    canonical_message,
    clean_params,
    num,
    redact_binary,
    safe,
    text_block,
    to_dict,
)
from lindeman_trace.wrappers._openai_compat import ChatChunkReducer, message_content, server_host

PROVIDER_ALIASES = {
    "bedrock": "amazon_bedrock",
    "bedrock_converse": "amazon_bedrock",
    "sagemaker": "amazon_sagemaker",
    "hosted_vllm": "vllm",
    "ollama_chat": "ollama",
}

LITELLM_FLAG = "lindeman_trace_litellm"

_KINDS = {
    "completion": ("chat", False),
    "acompletion": ("chat", True),
    "text_completion": ("text", False),
    "atext_completion": ("text", True),
    "embedding": ("embedding", False),
    "aembedding": ("embedding", True),
}


def resolve_provider(model: Any, hidden: Optional[dict] = None) -> tuple[str, Optional[str], Optional[str]]:
    """``(provider, litellm_provider, model_without_prefix)`` for a LiteLLM model string."""
    hidden = hidden or {}
    text = str(model) if model else ""
    raw = None
    resolved: Optional[str] = text or None
    if "/" in text:
        raw, resolved = text.split("/", 1)
    elif hidden.get("custom_llm_provider"):
        raw = hidden["custom_llm_provider"]
    if raw is None:
        return "litellm", None, resolved
    return PROVIDER_ALIASES.get(raw, raw), raw, resolved


def litellm_usage(usage: Any) -> Optional[dict]:
    """LiteLLM usage: ``prompt_tokens`` counts all input; cache reads and writes kept separate."""
    u = to_dict(usage)
    if not isinstance(u, dict) or not u:
        return None
    prompt = num(u.get("prompt_tokens"))
    output = num(u.get("completion_tokens"))
    result: dict[str, Any] = {"input_tokens": prompt, "output_tokens": output, "total_tokens": prompt + output}
    details: dict[str, Any] = {}
    p_details = u.get("prompt_tokens_details") or {}
    cached = p_details.get("cached_tokens") if isinstance(p_details, dict) else None
    if cached is None:
        cached = u.get("cache_read_input_tokens")
    if cached is not None:
        details["cache_read"] = num(cached)
    if u.get("cache_creation_input_tokens") is not None:
        details["cache_creation"] = num(u["cache_creation_input_tokens"])
    if details:
        result["input_token_details"] = details
    c_details = u.get("completion_tokens_details") or {}
    if isinstance(c_details, dict) and c_details.get("reasoning_tokens") is not None:
        result["output_token_details"] = {"reasoning": num(c_details["reasoning_tokens"])}
    return result


def hidden_params(response: Any) -> dict:
    hidden = getattr(response, "_hidden_params", None)
    if hidden is None and isinstance(response, dict):
        hidden = response.get("_hidden_params")
    return dict(hidden) if isinstance(hidden, dict) else {}


def response_metadata(response: Any, requested_model: Any) -> dict:
    """Provider/model resolution, api_base host and Router retry/fallback info."""
    hidden = hidden_params(response)
    resp = to_dict(response) if not isinstance(response, dict) else response
    resolved_name = hidden.get("litellm_model_name") or requested_model
    provider, raw, resolved = resolve_provider(resolved_name, hidden)
    md: dict[str, Any] = {
        "provider": provider,
        "litellm_provider": raw or hidden.get("custom_llm_provider"),
        "model": resolved or (resp or {}).get("model"),
        "litellm_requested_model": requested_model,
        "litellm_response_model": (resp or {}).get("model") if isinstance(resp, dict) else None,
        "server_host": server_host(hidden.get("api_base")),
        "litellm_model_id": hidden.get("model_id"),
        "latency_ms": hidden.get("_response_ms"),
    }
    headers = hidden.get("additional_headers") or {}
    for key, value in {**hidden, **(headers if isinstance(headers, dict) else {})}.items():
        lowered = str(key).lower()
        if "retries" in lowered or "fallback" in lowered:
            md["litellm_" + lowered.replace("x-litellm-", "").replace("-", "_")] = value
    return md


def chat_shape(response: Any) -> dict:
    resp = to_dict(response) or {}
    choices = resp.get("choices") or []
    first = choices[0] if choices else {}
    message = first.get("message") or {}
    return {
        "message": canonical_message(
            message_content(message), stop_reason=first.get("finish_reason"), model=resp.get("model"), id=resp.get("id")
        ),
        "usage": litellm_usage(resp.get("usage")),
    }


def text_shape(response: Any) -> dict:
    resp = to_dict(response) or {}
    choices = resp.get("choices") or []
    content = [text_block(c.get("text") or "") for c in choices] or [text_block("")]
    return {
        "message": canonical_message(
            content, stop_reason=choices[0].get("finish_reason") if choices else None, model=resp.get("model"), id=resp.get("id")
        ),
        "usage": litellm_usage(resp.get("usage")),
    }


def embedding_shape(response: Any) -> dict:
    resp = to_dict(response) or {}
    data = resp.get("data") or []
    dims = [{"dims": len(d.get("embedding") or [])} for d in data if isinstance(d, dict)]
    return {"embeddings": dims, "usage": litellm_usage(resp.get("usage")), "model": resp.get("model")}


SHAPERS = {"chat": chat_shape, "text": text_shape, "embedding": embedding_shape}
# Run names by call kind; async variants share the sync name.
RUN_NAMES = {"chat": "litellm.completion", "text": "litellm.text_completion", "embedding": "litellm.embedding"}


def call_inputs(kind: str, params: dict) -> dict:
    p = to_dict(clean_params(params))
    p.pop("api_key", None)
    if kind == "text":
        prompt = p.pop("prompt", None)
        return redact_binary({"messages": [{"role": "user", "content": prompt}], **p})
    return redact_binary(p)


def request_metadata(kind: str, params: dict) -> dict:
    provider, raw, resolved = resolve_provider(params.get("model"))
    return {
        "provider": provider,
        "litellm_provider": raw,
        "model": resolved,
        "model_type": {"chat": "chat", "text": "llm"}.get(kind, "embedding"),
        "litellm_requested_model": params.get("model"),
        "temperature": params.get("temperature"),
        "max_tokens": params.get("max_tokens", params.get("max_completion_tokens")),
        "stop": as_list(params.get("stop")),
        "server_host": server_host(params.get("api_base") or params.get("base_url")),
    }


def _bind(original: Callable, args: tuple, kwargs: dict) -> dict:
    try:
        sig = inspect.signature(original)
        bound = sig.bind_partial(*args, **kwargs)
        params = dict(bound.arguments)
        for name, param in sig.parameters.items():
            if param.kind is inspect.Parameter.VAR_KEYWORD and name in params:
                params.update(params.pop(name) or {})
            elif param.kind is inspect.Parameter.VAR_POSITIONAL and name in params:
                params.pop(name)
    except (TypeError, ValueError):
        params = dict(kwargs)
    params.pop("self", None)
    return params


def _make_wrapper(method: str, original: Callable, run_options: Optional[dict]) -> Callable:
    kind, is_async = _KINDS[method]
    is_async = is_async or inspect.iscoroutinefunction(original)
    run_kind = "embedding" if kind == "embedding" else "llm"
    name = RUN_NAMES[kind]

    def start(args: tuple, kwargs: dict) -> tuple[LLMCall, bool, Any]:
        params = _bind(original, args, kwargs)
        call = LLMCall(
            name=name,
            inputs=safe(call_inputs, kind, params, default={}) or {},
            metadata=safe(request_metadata, kind, params, default={}) or {},
            run_options=run_options,
            kind=run_kind,
        )
        if call.run is not None:
            call.run.extra[LITELLM_FLAG] = True
        return call, bool(params.get("stream")), params.get("model")

    def finish(call: LLMCall, response: Any, model: Any) -> None:
        call.add_metadata(safe(response_metadata, response, model, default={}) or {})
        outputs = safe(SHAPERS[kind], response, default=None)
        call.end(outputs=outputs if outputs is not None else {"output": to_dict(response)})

    def proxy(call: LLMCall, stream: Any, model: Any, use_async: bool) -> Any:
        reducer = ChatChunkReducer()
        state: dict = {"last": None}

        def on_item(chunk: Any) -> None:
            state["last"] = chunk
            call.token(reducer.add(chunk))

        def on_finish(error: Optional[BaseException]) -> None:
            shaped = safe(reducer.result, default=None)
            if state["last"] is not None:
                call.add_metadata(safe(response_metadata, state["last"], model, default={}) or {})
            if shaped is None:
                call.end(outputs={"output": None}, error=error)
                return
            outputs, md = shaped
            if reducer.usage is not None:
                outputs["usage"] = litellm_usage(reducer.usage)
            call.add_metadata(md)
            call.end(outputs=outputs, error=error)

        if use_async:
            return RecordedAsyncStream(stream, on_item, on_finish)
        return RecordedStream(stream, on_item, on_finish)

    if is_async:

        @functools.wraps(original)
        async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
            call, streaming, model = start(args, kwargs)
            try:
                coro = original(*args, **kwargs)
                if call.container is not None and inspect.iscoroutine(coro):
                    result = await asyncio.create_task(coro, context=call.container.context)
                else:
                    result = await coro
            except BaseException as exc:
                call.end(error=exc)
                raise
            if streaming and hasattr(result, "__aiter__"):
                return proxy(call, result, model, True)
            finish(call, result, model)
            return result

        return async_wrapper

    @functools.wraps(original)
    def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
        call, streaming, model = start(args, kwargs)
        try:
            if call.container is not None:
                result = call.container.context.run(original, *args, **kwargs)
            else:
                result = original(*args, **kwargs)
        except BaseException as exc:
            call.end(error=exc)
            raise
        if streaming and hasattr(result, "__iter__"):
            return proxy(call, result, model, False)
        finish(call, result, model)
        return result

    return sync_wrapper


def wrap_litellm(module_or_router: Any, *, run_options: Optional[dict] = None) -> Any:
    """Trace the ``litellm`` module's call functions or a ``litellm.Router`` in place.

    Do not combine with :class:`lindeman_trace.integrations.litellm.LindemanTraceCallback`
    for the same calls; the callback skips calls already traced by this wrapper.
    """
    target = module_or_router
    if getattr(target, "_lindeman_trace_wrapped", False):
        return target
    for method in _KINDS:
        original = getattr(target, method, None)
        if callable(original):
            setattr(target, method, _make_wrapper(method, original, run_options))
    try:
        target._lindeman_trace_wrapped = True
    except AttributeError:  # pragma: no cover
        pass
    return target

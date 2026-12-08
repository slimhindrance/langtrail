# Copyright 2026 Chris Lindeman
# SPDX-License-Identifier: Apache-2.0

"""``wrap_ollama``: trace the ``ollama`` Python client (``Client``, ``AsyncClient`` or the module).

``chat`` and ``generate`` (stream and non-stream) become ``llm`` runs;
``embed`` and ``embeddings`` become ``embedding`` runs. ``provider="ollama"``.
Token counts come from ``prompt_eval_count`` / ``eval_count``; Ollama's
nanosecond timings are stored in metadata along with tokens per second.
"""

from __future__ import annotations

import functools
import inspect
from typing import Any, Callable, Optional

from lindeman_trace.capture import RecordedAsyncStream, RecordedStream, _is_stream_result
from lindeman_trace.wrappers._common import (
    LLMCall,
    as_list,
    canonical_message,
    make_usage,
    redact_binary,
    safe,
    text_block,
    to_dict,
)

PROVIDER = "ollama"
_TIMING_KEYS = ("total_duration", "load_duration", "prompt_eval_duration", "eval_duration")


def _host(client: Any) -> Optional[str]:
    inner = getattr(client, "_client", None)
    base = getattr(inner, "base_url", None)
    return str(base) if base is not None else None


def _bind(original: Callable, args: tuple, kwargs: dict) -> dict:
    try:
        sig = inspect.signature(original)
        bound = sig.bind_partial(*args, **kwargs)
        params = dict(bound.arguments)
        for name, param in sig.parameters.items():
            if param.kind is inspect.Parameter.VAR_KEYWORD and name in params:
                params.update(params.pop(name) or {})
    except (TypeError, ValueError):
        params = dict(kwargs)
        if args:
            params["args"] = list(args)
    params.pop("self", None)
    return {k: v for k, v in params.items() if v is not None}


def _images(images: Any) -> Any:
    if not images:
        return images
    return [{"omitted_image": True, "size": len(i)} if isinstance(i, (bytes, str)) else str(i) for i in images]


def _inputs(kind: str, params: dict) -> dict:
    p = to_dict(dict(params))
    if kind == "chat":
        messages = []
        for m in p.pop("messages", None) or []:
            m = dict(m) if isinstance(m, dict) else {"content": m}
            if m.get("images"):
                m["images"] = _images(m["images"])
            messages.append(m)
        return redact_binary({"messages": messages, **p})
    if kind == "generate":
        messages = []
        if p.get("system"):
            messages.append({"role": "system", "content": p.pop("system")})
        user: dict = {"role": "user", "content": p.pop("prompt", None)}
        if p.get("images"):
            user["images"] = _images(p.pop("images"))
        messages.append(user)
        if isinstance(p.get("context"), list):
            p["context"] = {"tokens": len(p["context"])}
        return redact_binary({"messages": messages, **p})
    return redact_binary(p)


def _model_params(kind: str, params: dict, host: Optional[str]) -> dict:
    options = to_dict(params.get("options")) or {}
    if not isinstance(options, dict):
        options = {}
    return {
        "provider": PROVIDER,
        "model": params.get("model"),
        "model_type": {"chat": "chat", "generate": "llm"}.get(kind, "embedding"),
        "temperature": options.get("temperature"),
        "max_tokens": options.get("num_predict"),
        "stop": as_list(options.get("stop")),
        "ollama_keep_alive": params.get("keep_alive"),
        "ollama_think": params.get("think"),
        "ollama_format": params.get("format") if isinstance(params.get("format"), str) else None,
        "ollama_host": host,
    }


def _timing_metadata(resp: dict) -> dict:
    md: dict[str, Any] = {f"ollama_{k}_ns": resp.get(k) for k in _TIMING_KEYS if resp.get(k) is not None}
    eval_count, eval_ns = resp.get("eval_count"), resp.get("eval_duration")
    if eval_count and eval_ns:
        md["tokens_per_second"] = round(eval_count / (eval_ns / 1e9), 2)
    prompt_count, prompt_ns = resp.get("prompt_eval_count"), resp.get("prompt_eval_duration")
    if prompt_count and prompt_ns:
        md["prompt_tokens_per_second"] = round(prompt_count / (prompt_ns / 1e9), 2)
    if resp.get("total_duration"):
        md["latency_ms"] = round(resp["total_duration"] / 1e6, 3)
    if resp.get("done_reason"):
        md["ollama_done_reason"] = resp["done_reason"]
    return md


def _usage(resp: dict) -> Optional[dict]:
    if resp.get("prompt_eval_count") is None and resp.get("eval_count") is None:
        return None
    return make_usage(uncached_input=resp.get("prompt_eval_count"), output=resp.get("eval_count"))


def _tool_blocks(calls: Any) -> list:
    blocks = []
    for call in calls or []:
        fn = (call or {}).get("function") or {}
        blocks.append({"type": "tool_use", "id": None, "name": fn.get("name"), "input": fn.get("arguments")})
    return blocks


def _content(thinking: Optional[str], text: Optional[str], tool_calls: Any) -> list:
    content: list = []
    if thinking:
        content.append({"type": "thinking", "thinking": thinking})
    if text or not tool_calls:
        content.append(text_block(text or ""))
    content += _tool_blocks(tool_calls)
    return content


def _raw(resp: dict) -> dict:
    raw = dict(resp)
    if isinstance(raw.get("context"), list):
        raw["context"] = {"tokens": len(raw["context"])}
    if isinstance(raw.get("embeddings"), list):
        raw["embeddings"] = [{"dims": len(e)} for e in raw["embeddings"]]
    if isinstance(raw.get("embedding"), list):
        raw["embedding"] = {"dims": len(raw["embedding"])}
    return raw


def _outputs(kind: str, response: Any) -> tuple[dict, dict]:
    resp = to_dict(response) or {}
    md = _timing_metadata(resp)
    if kind in ("embed", "embeddings"):
        vectors = resp.get("embeddings") or ([resp["embedding"]] if resp.get("embedding") else [])
        return {
            "embeddings": [{"dims": len(v)} for v in vectors],
            "usage": _usage(resp),
            "raw": _raw(resp),
        }, md
    if kind == "chat":
        msg = resp.get("message") or {}
        content = _content(msg.get("thinking"), msg.get("content"), msg.get("tool_calls"))
    else:
        content = _content(resp.get("thinking"), resp.get("response"), None)
    return {
        "message": canonical_message(content, stop_reason=resp.get("done_reason"), model=resp.get("model")),
        "usage": _usage(resp),
        "raw": _raw(resp),
    }, md


class _StreamReducer:
    def __init__(self, kind: str) -> None:
        self.kind = kind
        self.text: list[str] = []
        self.thinking: list[str] = []
        self.tool_calls: list = []
        self.final: dict = {}
        self.chunks = 0

    def add(self, chunk: Any) -> Optional[str]:
        data = to_dict(chunk) or {}
        self.chunks += 1
        if self.kind == "chat":
            msg = data.get("message") or {}
            piece, thought = msg.get("content"), msg.get("thinking")
            self.tool_calls += msg.get("tool_calls") or []
        else:
            piece, thought = data.get("response"), data.get("thinking")
        if piece:
            self.text.append(piece)
        if thought:
            self.thinking.append(thought)
        if data.get("done") or data.get("done_reason") or data.get("eval_count") is not None:
            self.final = data
        elif not self.final.get("model") and data.get("model"):
            self.final = {"model": data.get("model")}
        return piece or thought

    def result(self) -> tuple[dict, dict]:
        final = dict(self.final)
        md = _timing_metadata(final)
        md["ollama_stream_chunks"] = self.chunks
        content = _content("".join(self.thinking) or None, "".join(self.text), self.tool_calls)
        outputs = {
            "message": canonical_message(content, stop_reason=final.get("done_reason"), model=final.get("model")),
            "usage": _usage(final),
        }
        return outputs, md


def _make_wrapper(kind: str, original: Callable, host: Optional[str], run_options: Optional[dict]) -> Callable:
    run_kind = "embedding" if kind in ("embed", "embeddings") else "llm"
    name = f"ollama.{kind}"

    def start(args: tuple, kwargs: dict) -> tuple[LLMCall, bool]:
        params = _bind(original, args, kwargs)
        inputs = safe(_inputs, kind, params, default=None) or {"params": redact_binary(to_dict(params))}
        md = safe(_model_params, kind, params, host, default={"provider": PROVIDER}) or {"provider": PROVIDER}
        call = LLMCall(name=name, inputs=inputs, metadata=md, run_options=run_options, kind=run_kind)
        return call, bool(params.get("stream"))

    def finish(call: LLMCall, response: Any) -> None:
        shaped = safe(_outputs, kind, response, default=None)
        if shaped is None:
            call.end(outputs={"output": to_dict(response)})
            return
        outputs, md = shaped
        call.add_metadata(md)
        call.end(outputs=outputs)

    def stream_proxy(call: LLMCall, result: Any) -> Any:
        reducer = _StreamReducer(kind)

        def on_item(chunk: Any) -> None:
            call.token(reducer.add(chunk))

        def on_finish(error: Optional[BaseException]) -> None:
            shaped = safe(reducer.result, default=None)
            if shaped is not None:
                call.add_metadata(shaped[1])
                call.end(outputs=shaped[0], error=error)
            else:
                call.end(outputs={"output": None}, error=error)

        if hasattr(result, "__aiter__"):
            return RecordedAsyncStream(result, on_item, on_finish)
        return RecordedStream(result, on_item, on_finish)

    if inspect.iscoroutinefunction(original):

        @functools.wraps(original)
        async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
            call, streaming = start(args, kwargs)
            try:
                result = await original(*args, **kwargs)
            except BaseException as exc:
                call.end(error=exc)
                raise
            if streaming and (hasattr(result, "__aiter__") or _is_stream_result(result)):
                return stream_proxy(call, result)
            finish(call, result)
            return result

        return async_wrapper

    @functools.wraps(original)
    def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
        call, streaming = start(args, kwargs)
        try:
            result = original(*args, **kwargs)
        except BaseException as exc:
            call.end(error=exc)
            raise
        if streaming and _is_stream_result(result):
            return stream_proxy(call, result)
        finish(call, result)
        return result

    return sync_wrapper


def wrap_ollama(client: Any, *, run_options: Optional[dict] = None) -> Any:
    """Trace an ``ollama.Client``, ``ollama.AsyncClient`` or the ``ollama`` module in place.

    ``run_options`` may hold ``metadata``, ``tags``, ``ledger`` and ``project``.
    """
    if getattr(client, "_lindeman_trace_wrapped", False):
        return client
    host = _host(client)
    for kind in ("chat", "generate", "embed", "embeddings"):
        original = getattr(client, kind, None)
        if callable(original):
            setattr(client, kind, _make_wrapper(kind, original, host, run_options))
    try:
        client._lindeman_trace_wrapped = True
    except AttributeError:  # pragma: no cover
        pass
    return client

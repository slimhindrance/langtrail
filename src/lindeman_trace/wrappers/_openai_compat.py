# Copyright 2026 Chris Lindeman
# SPDX-License-Identifier: Apache-2.0

"""``wrap_openai_compatible``: trace the ``openai`` client pointed at a local server.

For llama.cpp server, LM Studio, MLX servers, vLLM (``provider="vllm"``),
Ollama's OpenAI endpoint and similar. Only ``chat.completions.create`` (sync,
async, ``stream=True``) is traced. ``provider`` is the ``provider``
argument; the server host is recorded from the client's ``base_url``.
"""

from __future__ import annotations

import functools
import inspect
from typing import Any, Callable, Optional
from urllib.parse import urlsplit

from lindeman_trace.capture import RecordedAsyncStream, RecordedStream
from lindeman_trace.wrappers._bedrock_formats import openai_usage
from lindeman_trace.wrappers._common import (
    LLMCall,
    as_list,
    canonical_message,
    clean_params,
    parse_json_maybe,
    redact_binary,
    safe,
    text_block,
    to_dict,
)


def server_host(base_url: Any) -> Optional[str]:
    if not base_url:
        return None
    parts = urlsplit(str(base_url))
    return parts.netloc or None


def chat_params(params: dict) -> dict:
    return {
        "model": params.get("model"),
        "model_type": "chat",
        "temperature": params.get("temperature"),
        "max_tokens": params.get("max_tokens", params.get("max_completion_tokens")),
        "stop": as_list(params.get("stop")),
    }


def message_content(message: dict) -> list:
    content: list = []
    reasoning = message.get("reasoning_content") or message.get("reasoning")
    if reasoning:
        content.append({"type": "thinking", "thinking": reasoning})
    text = message.get("content")
    if isinstance(text, str) and text:
        content.append(text_block(text))
    elif text:
        content.append({"type": "content", "content": text})
    for call in message.get("tool_calls") or []:
        fn = call.get("function") or {}
        content.append(
            {"type": "tool_use", "id": call.get("id"), "name": fn.get("name"), "input": parse_json_maybe(fn.get("arguments"))}
        )
    if not content:
        content.append(text_block(""))
    return content


def timings_metadata(timings: Any) -> dict:
    """llama.cpp server ``timings`` block."""
    if not isinstance(timings, dict):
        return {}
    md = {"server_timings": timings}
    if timings.get("predicted_per_second") is not None:
        md["tokens_per_second"] = round(float(timings["predicted_per_second"]), 2)
    if timings.get("prompt_per_second") is not None:
        md["prompt_tokens_per_second"] = round(float(timings["prompt_per_second"]), 2)
    return md


def chat_outputs(response: Any) -> tuple[dict, dict]:
    resp = to_dict(response) or {}
    choices = resp.get("choices") or []
    first = choices[0] if choices else {}
    message = first.get("message") or {}
    outputs = {
        "message": canonical_message(
            message_content(message),
            stop_reason=first.get("finish_reason"),
            model=resp.get("model"),
            id=resp.get("id"),
            role=message.get("role") or "assistant",
        ),
        "usage": openai_usage(resp.get("usage")),
        "raw": resp,
    }
    md = {"finish_reason": first.get("finish_reason"), **timings_metadata(resp.get("timings"))}
    if len(choices) > 1:
        outputs["choices"] = choices
    return outputs, md


class ChatChunkReducer:
    """Reduces OpenAI-style chat completion chunks (content, reasoning, tool calls, usage)."""

    def __init__(self) -> None:
        self.text: list[str] = []
        self.reasoning: list[str] = []
        self.tool_calls: dict[int, dict] = {}
        self.role = "assistant"
        self.finish_reason: Any = None
        self.usage: Any = None
        self.model: Any = None
        self.id: Any = None
        self.timings: Any = None
        self.chunks = 0

    def add(self, chunk: Any) -> Optional[str]:
        data = to_dict(chunk) or {}
        self.chunks += 1
        self.model = data.get("model") or self.model
        self.id = data.get("id") or self.id
        if data.get("usage"):
            self.usage = data["usage"]
        if data.get("timings"):
            self.timings = data["timings"]
        token: Optional[str] = None
        for choice in data.get("choices") or []:
            if choice.get("index", 0) != 0:
                continue
            delta = choice.get("delta") or {}
            if delta.get("role"):
                self.role = delta["role"]
            if delta.get("content"):
                self.text.append(delta["content"])
                token = delta["content"]
            reasoning = delta.get("reasoning_content") or delta.get("reasoning")
            if reasoning:
                self.reasoning.append(reasoning)
                token = token or reasoning
            for call in delta.get("tool_calls") or []:
                entry = self.tool_calls.setdefault(call.get("index", 0), {"id": None, "type": "function", "name": "", "arguments": ""})
                entry["id"] = entry["id"] or call.get("id")
                fn = call.get("function") or {}
                entry["name"] += fn.get("name") or ""
                entry["arguments"] += fn.get("arguments") or ""
            if choice.get("finish_reason"):
                self.finish_reason = choice["finish_reason"]
        return token

    def result(self) -> tuple[dict, dict]:
        message = {
            "role": self.role,
            "content": "".join(self.text),
            "reasoning_content": "".join(self.reasoning) or None,
            "tool_calls": [
                {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}
                for _, c in sorted(self.tool_calls.items())
            ],
        }
        outputs = {
            "message": canonical_message(
                message_content(message), stop_reason=self.finish_reason, model=self.model, id=self.id, role=self.role
            ),
            "usage": openai_usage(to_dict(self.usage)) if self.usage else None,
        }
        md = {"finish_reason": self.finish_reason, "stream_chunks": self.chunks, **timings_metadata(self.timings)}
        return outputs, md


def chat_inputs(params: dict) -> dict:
    return redact_binary(to_dict(clean_params(params)))


def _make_create(original: Callable, provider: str, host: Optional[str], base_url: Optional[str], run_options: Optional[dict]) -> Callable:
    def start(kwargs: dict) -> tuple[LLMCall, bool]:
        params = clean_params(kwargs)
        md = {
            "provider": provider,
            **chat_params(params),
            "server_host": host,
            "server_base_url": base_url,
        }
        call = LLMCall(name="openai_compatible.chat.completions", inputs=chat_inputs(params), metadata=md, run_options=run_options)
        return call, bool(params.get("stream"))

    def finish(call: LLMCall, response: Any) -> None:
        shaped = safe(chat_outputs, response, default=None)
        if shaped is None:
            call.end(outputs={"output": to_dict(response)})
            return
        call.add_metadata(shaped[1])
        call.end(outputs=shaped[0])

    def proxy(call: LLMCall, stream: Any) -> Any:
        reducer = ChatChunkReducer()

        def on_item(chunk: Any) -> None:
            call.token(reducer.add(chunk))

        def on_finish(error: Optional[BaseException]) -> None:
            shaped = safe(reducer.result, default=None)
            if shaped is not None:
                call.add_metadata(shaped[1])
                call.end(outputs=shaped[0], error=error)
            else:
                call.end(outputs={"output": None}, error=error)

        if hasattr(stream, "__aiter__"):
            return RecordedAsyncStream(stream, on_item, on_finish)
        return RecordedStream(stream, on_item, on_finish)

    is_async = inspect.iscoroutinefunction(original) or inspect.iscoroutinefunction(
        getattr(original, "__wrapped__", None)
    )
    if is_async:

        @functools.wraps(original)
        async def acreate(*args: Any, **kwargs: Any) -> Any:
            call, streaming = start(kwargs)
            try:
                result = await original(*args, **kwargs)
            except BaseException as exc:
                call.end(error=exc)
                raise
            if streaming:
                return proxy(call, result)
            finish(call, result)
            return result

        return acreate

    @functools.wraps(original)
    def create(*args: Any, **kwargs: Any) -> Any:
        call, streaming = start(kwargs)
        try:
            result = original(*args, **kwargs)
        except BaseException as exc:
            call.end(error=exc)
            raise
        if streaming:
            return proxy(call, result)
        finish(call, result)
        return result

    return create


def wrap_openai_compatible(client: Any, *, provider: str = "local", run_options: Optional[dict] = None) -> Any:
    """Trace ``client.chat.completions.create`` of an ``openai.OpenAI``/``AsyncOpenAI`` client.

    Use ``provider="vllm"`` for a vLLM server, ``"llamacpp"``, ``"lmstudio"``,
    ``"mlx"`` and so on; it becomes ``provider``.
    """
    completions = getattr(getattr(client, "chat", None), "completions", None)
    if completions is None or getattr(completions, "_lindeman_trace_wrapped", False):
        return client
    base_url = getattr(client, "base_url", None)
    base = str(base_url) if base_url is not None else None
    original = completions.create
    completions.create = _make_create(original, provider, server_host(base), base, run_options)
    try:
        completions._lindeman_trace_wrapped = True
    except AttributeError:  # pragma: no cover
        pass
    return client

# Copyright 2026 Chris Lindeman
# SPDX-License-Identifier: Apache-2.0

"""Anthropic Messages API shaping, shared by wrap_anthropic and Bedrock invoke_model."""

from __future__ import annotations

import copy
from typing import Any, Optional

from lindeman_trace.wrappers._common import as_list, make_usage, parse_json_maybe, redact_binary, to_dict


def anthropic_usage(usage: Any) -> Optional[dict]:
    """Corrected mapping: input = uncached + cache reads + cache writes; reads/writes kept apart."""
    usage = to_dict(usage)
    if not isinstance(usage, dict):
        return None
    return make_usage(
        uncached_input=usage.get("input_tokens"),
        output=usage.get("output_tokens"),
        cache_read=usage.get("cache_read_input_tokens") if "cache_read_input_tokens" in usage else None,
        cache_creation=(
            usage.get("cache_creation_input_tokens") if "cache_creation_input_tokens" in usage else None
        ),
    )


def anthropic_inputs(params: dict) -> dict:
    """``system`` becomes the first message; binaries become size placeholders."""
    params = dict(params)
    messages = list(params.pop("messages", None) or [])
    system = params.pop("system", None)
    if system is not None:
        messages = [{"role": "system", "content": system}, *messages]
    return redact_binary(to_dict({"messages": messages, **params}))


def anthropic_params(params: dict) -> dict:
    return {
        "model": params.get("model"),
        "temperature": params.get("temperature"),
        "max_tokens": params.get("max_tokens"),
        "stop": as_list(params.get("stop_sequences")),
    }


def anthropic_outputs(message: Any, model: Any = None) -> dict:
    msg = to_dict(message)
    if not isinstance(msg, dict):
        return {"output": msg}
    usage = anthropic_usage(msg.get("usage"))
    shaped = {
        "role": msg.get("role", "assistant"),
        "content": msg.get("content") or [],
        "stop_reason": msg.get("stop_reason"),
        "stop_sequence": msg.get("stop_sequence"),
        "model": msg.get("model") or model,
        "id": msg.get("id"),
    }
    return {"message": shaped, "usage": usage}


class AnthropicAccumulator:
    """Rebuilds a Message from streaming events, keeping tool input JSON, thinking and signatures."""

    def __init__(self) -> None:
        self.message: Optional[dict] = None
        self.blocks: dict[int, dict] = {}
        self.json_parts: dict[int, list[str]] = {}
        self.usage: dict = {}
        self.events = 0

    def add(self, event: Any) -> Optional[str]:
        """Apply one event; return any text/thinking delta for a ``new_token`` event."""
        ev = to_dict(event)
        if not isinstance(ev, dict):
            return None
        self.events += 1
        kind = ev.get("type")
        if kind == "message_start":
            self.message = copy.deepcopy(ev.get("message") or {})
            self.usage.update({k: v for k, v in (self.message.get("usage") or {}).items() if v is not None})
        elif kind == "content_block_start":
            index = ev.get("index", len(self.blocks))
            block = copy.deepcopy(ev.get("content_block") or {})
            if block.get("type") in ("tool_use", "server_tool_use"):
                self.json_parts[index] = []
            self.blocks[index] = block
        elif kind == "content_block_delta":
            index = ev.get("index", 0)
            delta = ev.get("delta") or {}
            block = self.blocks.setdefault(index, {"type": "text", "text": ""})
            dtype = delta.get("type")
            if dtype == "text_delta":
                block["text"] = block.get("text", "") + (delta.get("text") or "")
                return delta.get("text")
            if dtype == "input_json_delta":
                self.json_parts.setdefault(index, []).append(delta.get("partial_json") or "")
            elif dtype == "thinking_delta":
                block["thinking"] = block.get("thinking", "") + (delta.get("thinking") or "")
                return delta.get("thinking")
            elif dtype == "signature_delta":
                block["signature"] = block.get("signature", "") + (delta.get("signature") or "")
            elif dtype == "citations_delta":
                block.setdefault("citations", []).append(delta.get("citation"))
        elif kind == "content_block_stop":
            self._finish_block(ev.get("index", 0))
        elif kind == "message_delta":
            delta = ev.get("delta") or {}
            if self.message is None:
                self.message = {}
            for key in ("stop_reason", "stop_sequence"):
                if key in delta:
                    self.message[key] = delta[key]
            self.usage.update({k: v for k, v in (ev.get("usage") or {}).items() if v is not None})
        return None

    def _finish_block(self, index: int) -> None:
        parts = self.json_parts.pop(index, None)
        if parts is not None and index in self.blocks:
            self.blocks[index]["input"] = parse_json_maybe("".join(parts))

    def result(self, model: Any = None) -> Optional[dict]:
        if self.message is None and not self.blocks:
            return None
        for index in list(self.json_parts):
            self._finish_block(index)
        msg = dict(self.message or {})
        msg["content"] = [self.blocks[i] for i in sorted(self.blocks)]
        msg["usage"] = self.usage or None
        out = anthropic_outputs(msg, model)
        if not self.usage:
            out["usage"] = None
        return out

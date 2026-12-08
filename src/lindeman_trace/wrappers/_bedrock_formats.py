# Copyright 2026 Chris Lindeman
# SPDX-License-Identifier: Apache-2.0

"""Bedrock model ids, families, and request/response/stream shaping per family.

Converse-style shapes (also used by Amazon Nova's native format) and the
native InvokeModel formats of Anthropic, Amazon Nova/Titan, Meta Llama,
Mistral, Cohere and OpenAI-style models (DeepSeek, gpt-oss, Qwen). Unknown
families keep the decoded body under ``raw``.
"""

from __future__ import annotations

import json
from typing import Any, Optional

from lindeman_trace.wrappers._anthropic_format import AnthropicAccumulator, anthropic_inputs, anthropic_outputs
from lindeman_trace.wrappers._common import (
    as_list,
    canonical_message,
    make_usage,
    num,
    parse_json_maybe,
    redact_binary,
    text_block,
)

PROVIDER = "amazon_bedrock"
_GEO_PREFIXES = {"us", "eu", "apac", "ap", "global", "us-gov", "jp", "au", "ca"}


# ---------------------------------------------------------------- model ids
def model_base(model_id: Any) -> str:
    """Strip ARN and cross-Region inference-profile prefixes: ``us.anthropic.x`` -> ``anthropic.x``."""
    text = str(model_id or "")
    if text.startswith("arn:"):
        resource = text.split(":", 5)[-1]
        text = resource.split("/", 1)[-1]
    first, _, rest = text.partition(".")
    if rest and first in _GEO_PREFIXES:
        text = rest
    return text


def model_family(model_id: Any) -> str:
    base = model_base(model_id).lower()
    vendor = base.split(".", 1)[0]
    if vendor == "amazon":
        if "nova" in base:
            return "amazon-nova"
        if "titan-embed" in base:
            return "amazon-titan-embed"
        if "titan" in base:
            return "amazon-titan"
        return "amazon"
    if vendor == "cohere":
        return "cohere-embed" if "embed" in base else "cohere"
    if vendor in ("anthropic", "meta", "mistral"):
        return vendor
    if vendor in ("deepseek", "openai", "qwen"):
        return "openai-chat"
    return vendor or "unknown"


def model_metadata(model_id: Any, region: Optional[str]) -> dict:
    md = {
        "provider": PROVIDER,
        "model": model_id,
        "model_base": model_base(model_id),
        "model_type": "chat",
        "bedrock_model_family": model_family(model_id),
        "bedrock_region": region,
    }
    text = str(model_id or "")
    if text.startswith("arn:"):
        md["bedrock_model_arn"] = text
        if "inference-profile/" in text:
            md["bedrock_inference_profile"] = text.split("/", 1)[-1]
    elif text.split(".", 1)[0] in _GEO_PREFIXES:
        md["bedrock_inference_profile"] = text
    return md


def response_metadata(resp: Any) -> dict:
    if not isinstance(resp, dict):
        return {}
    meta = resp.get("ResponseMetadata") or {}
    headers = meta.get("HTTPHeaders") or {}
    return {
        "bedrock_request_id": meta.get("RequestId") or headers.get("x-amzn-requestid"),
        "bedrock_http_status": meta.get("HTTPStatusCode"),
    }


def header_usage(resp: Any) -> tuple[Optional[dict], dict]:
    """Token counts from ``x-amzn-bedrock-*`` response headers (InvokeModel)."""
    headers = ((resp or {}).get("ResponseMetadata") or {}).get("HTTPHeaders") or {}
    found = {
        k: headers[k]
        for k in (
            "x-amzn-bedrock-input-token-count",
            "x-amzn-bedrock-output-token-count",
            "x-amzn-bedrock-cache-read-input-token-count",
            "x-amzn-bedrock-cache-write-input-token-count",
            "x-amzn-bedrock-invocation-latency",
        )
        if k in headers
    }
    md = {
        "bedrock_header_input_tokens": num(found.get("x-amzn-bedrock-input-token-count"))
        if "x-amzn-bedrock-input-token-count" in found
        else None,
        "bedrock_header_output_tokens": num(found.get("x-amzn-bedrock-output-token-count"))
        if "x-amzn-bedrock-output-token-count" in found
        else None,
        "bedrock_latency_ms": num(found.get("x-amzn-bedrock-invocation-latency"))
        if "x-amzn-bedrock-invocation-latency" in found
        else None,
    }
    if "x-amzn-bedrock-input-token-count" not in found and "x-amzn-bedrock-output-token-count" not in found:
        return None, md
    usage = make_usage(
        uncached_input=found.get("x-amzn-bedrock-input-token-count"),
        output=found.get("x-amzn-bedrock-output-token-count"),
        cache_read=found.get("x-amzn-bedrock-cache-read-input-token-count"),
        cache_creation=found.get("x-amzn-bedrock-cache-write-input-token-count"),
    )
    return usage, md


# ------------------------------------------------------------ converse shapes
def converse_usage(usage: Any) -> Optional[dict]:
    if not isinstance(usage, dict):
        return None
    read_key = next((k for k in ("cacheReadInputTokens", "cacheReadInputTokenCount") if k in usage), None)
    write_key = next((k for k in ("cacheWriteInputTokens", "cacheWriteInputTokenCount") if k in usage), None)
    return make_usage(
        uncached_input=usage.get("inputTokens"),
        output=usage.get("outputTokens"),
        cache_read=usage.get(read_key) if read_key else None,
        cache_creation=usage.get(write_key) if write_key else None,
    )


def converse_block(block: Any) -> Any:
    """Bedrock content block -> Anthropic-style block (unknown kinds kept with a ``type``)."""
    if not isinstance(block, dict):
        return block
    if "text" in block and len(block) == 1:
        return text_block(block["text"])
    if "toolUse" in block:
        tool = block["toolUse"] or {}
        return {"type": "tool_use", "id": tool.get("toolUseId"), "name": tool.get("name"), "input": tool.get("input")}
    if "reasoningContent" in block:
        rc = block["reasoningContent"] or {}
        if "reasoningText" in rc:
            rt = rc["reasoningText"] or {}
            return {"type": "thinking", "thinking": rt.get("text", ""), "signature": rt.get("signature")}
        if "redactedContent" in rc:
            data = rc["redactedContent"]
            size = len(data) if isinstance(data, (bytes, bytearray, str)) else None
            return {"type": "redacted_thinking", "omitted_bytes": size}
    for key in block:
        return {"type": key, **redact_binary(block)}
    return block


def converse_inputs(kwargs: dict) -> dict:
    params = dict(kwargs)
    messages = list(params.pop("messages", None) or [])
    system = params.pop("system", None)
    if system:
        messages = [{"role": "system", "content": system}, *messages]
    return redact_binary({"messages": messages, **params})


def converse_params(kwargs: dict) -> dict:
    cfg = kwargs.get("inferenceConfig") or {}
    guard = kwargs.get("guardrailConfig") or {}
    return {
        "temperature": cfg.get("temperature"),
        "max_tokens": cfg.get("maxTokens"),
        "stop": as_list(cfg.get("stopSequences")),
        "bedrock_guardrail_id": guard.get("guardrailIdentifier"),
        "bedrock_guardrail_version": guard.get("guardrailVersion"),
    }


def converse_outputs(resp: dict, model_id: Any) -> tuple[dict, dict]:
    """Return ``(outputs, metadata)`` for a Converse response."""
    msg = ((resp.get("output") or {}).get("message")) or {}
    content = [converse_block(b) for b in msg.get("content") or []]
    meta = response_metadata(resp)
    stop = resp.get("stopReason")
    usage = converse_usage(resp.get("usage"))
    outputs = {
        "message": canonical_message(
            content, stop_reason=stop, model=model_id, id=meta.get("bedrock_request_id"), role=msg.get("role", "assistant")
        ),
        "usage": usage,
        "raw": redact_binary({k: v for k, v in resp.items() if k != "ResponseMetadata"}),
    }
    trace = resp.get("trace")
    if isinstance(trace, dict) and trace.get("guardrail"):
        outputs["guardrail_trace"] = trace["guardrail"]
    md = {
        **meta,
        "bedrock_latency_ms": (resp.get("metrics") or {}).get("latencyMs"),
        "bedrock_stop_reason": stop,
        "bedrock_guardrail_intervened": True if stop == "guardrail_intervened" else None,
    }
    return outputs, md


class BedrockStreamError(Exception):
    """An exception event delivered inside a Bedrock event stream."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.response = {"Error": {"Code": code, "Message": message}}


class ConverseStreamAccumulator:
    """Reduces ConverseStream events (also Amazon Nova's native stream events)."""

    def __init__(self) -> None:
        self.role = "assistant"
        self.blocks: dict[int, dict] = {}
        self.tool_json: dict[int, list[str]] = {}
        self.stop_reason: Any = None
        self.additional: Any = None
        self.usage_raw: Optional[dict] = None
        self.metrics: Optional[dict] = None
        self.trace: Optional[dict] = None
        self.error: Optional[BedrockStreamError] = None
        self.events = 0

    def add(self, event: Any) -> Optional[str]:
        if not isinstance(event, dict):
            return None
        self.events += 1
        if "messageStart" in event:
            self.role = (event["messageStart"] or {}).get("role", self.role)
        if "contentBlockStart" in event:
            data = event["contentBlockStart"] or {}
            index = data.get("contentBlockIndex", len(self.blocks))
            start = data.get("start") or {}
            if "toolUse" in start:
                tool = start["toolUse"] or {}
                self.blocks[index] = {"type": "tool_use", "id": tool.get("toolUseId"), "name": tool.get("name"), "input": {}}
                self.tool_json[index] = []
        if "contentBlockDelta" in event:
            data = event["contentBlockDelta"] or {}
            index = data.get("contentBlockIndex", 0)
            delta = data.get("delta") or {}
            if "text" in delta:
                block = self.blocks.setdefault(index, text_block(""))
                block["text"] = block.get("text", "") + (delta["text"] or "")
                return delta["text"]
            if "toolUse" in delta:
                self.blocks.setdefault(index, {"type": "tool_use", "id": None, "name": None, "input": {}})
                self.tool_json.setdefault(index, []).append((delta["toolUse"] or {}).get("input") or "")
            if "reasoningContent" in delta:
                rc = delta["reasoningContent"] or {}
                block = self.blocks.setdefault(index, {"type": "thinking", "thinking": "", "signature": None})
                if "text" in rc:
                    block["thinking"] = block.get("thinking", "") + (rc["text"] or "")
                    return rc["text"]
                if "signature" in rc:
                    block["signature"] = (block.get("signature") or "") + (rc["signature"] or "")
                if "redactedContent" in rc:
                    block["type"] = "redacted_thinking"
                    data_ = rc["redactedContent"]
                    block["omitted_bytes"] = len(data_) if isinstance(data_, (bytes, str)) else None
        if "contentBlockStop" in event:
            index = (event["contentBlockStop"] or {}).get("contentBlockIndex", 0)
            self._finish_tool(index)
        if "messageStop" in event:
            data = event["messageStop"] or {}
            self.stop_reason = data.get("stopReason")
            self.additional = data.get("additionalModelResponseFields")
        if "metadata" in event:
            data = event["metadata"] or {}
            self.usage_raw = data.get("usage", self.usage_raw)
            self.metrics = data.get("metrics", self.metrics)
            self.trace = data.get("trace", self.trace)
        for key, value in event.items():
            if key.endswith("Exception") and self.error is None:
                message = (value or {}).get("message", "") if isinstance(value, dict) else str(value)
                self.error = BedrockStreamError(key, message)
        return None

    def _finish_tool(self, index: int) -> None:
        parts = self.tool_json.pop(index, None)
        if parts is not None and index in self.blocks:
            self.blocks[index]["input"] = parse_json_maybe("".join(parts))

    def result(self, model_id: Any, request_id: Any = None) -> tuple[dict, dict]:
        for index in list(self.tool_json):
            self._finish_tool(index)
        content = [self.blocks[i] for i in sorted(self.blocks)]
        outputs: dict = {
            "message": canonical_message(content, stop_reason=self.stop_reason, model=model_id, id=request_id, role=self.role),
            # A stream abandoned before the metadata event has no usage: record null, not zeros.
            "usage": converse_usage(self.usage_raw),
        }
        if self.additional:
            outputs["additional_model_response_fields"] = self.additional
        if self.trace and self.trace.get("guardrail"):
            outputs["guardrail_trace"] = self.trace["guardrail"]
        md = {
            "bedrock_latency_ms": (self.metrics or {}).get("latencyMs"),
            "bedrock_stop_reason": self.stop_reason,
            "bedrock_guardrail_intervened": True if self.stop_reason == "guardrail_intervened" else None,
            "bedrock_stream_events": self.events,
        }
        return outputs, md


# ------------------------------------------------------------ invoke_model
def decode_body(body: Any) -> Any:
    if body is None:
        return None
    if isinstance(body, (bytes, bytearray)):
        try:
            return json.loads(bytes(body).decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            return {"omitted_bytes": len(body)}
    if isinstance(body, str):
        try:
            return json.loads(body)
        except ValueError:
            return {"omitted_chars": len(body)}
    return body


def _cohere_role(role: Any) -> str:
    return {"USER": "user", "CHATBOT": "assistant", "SYSTEM": "system", "TOOL": "tool"}.get(str(role).upper(), str(role).lower())


def _prepend_system(messages: list, system: Any) -> list:
    if system:
        return [{"role": "system", "content": system}, *messages]
    return messages


def invoke_request(family: str, body: Any) -> tuple[dict, dict, str]:
    """Return ``(inputs, model_params, model_type)`` for an InvokeModel request body."""
    if not isinstance(body, dict):
        return {"body": body}, {}, "chat"
    b = dict(body)
    if family == "anthropic":
        params = {
            "temperature": b.get("temperature"),
            "max_tokens": b.get("max_tokens"),
            "stop": as_list(b.get("stop_sequences")),
        }
        return anthropic_inputs(b), params, "chat"
    if family == "amazon-nova":
        cfg = b.get("inferenceConfig") or {}
        messages = _prepend_system(list(b.pop("messages", None) or []), b.pop("system", None))
        params = {
            "temperature": cfg.get("temperature"),
            "max_tokens": cfg.get("max_new_tokens", cfg.get("maxTokens")),
            "stop": as_list(cfg.get("stopSequences")),
        }
        return redact_binary({"messages": messages, **b}), params, "chat"
    if family == "amazon-titan":
        cfg = b.get("textGenerationConfig") or {}
        text = b.pop("inputText", None)
        params = {
            "temperature": cfg.get("temperature"),
            "max_tokens": cfg.get("maxTokenCount"),
            "stop": as_list(cfg.get("stopSequences")),
        }
        return {"messages": [{"role": "user", "content": text}], **b}, params, "llm"
    if family in ("amazon-titan-embed", "cohere-embed"):
        return redact_binary(b), {}, "embedding"
    if family == "meta":
        prompt = b.pop("prompt", None)
        params = {"temperature": b.get("temperature"), "max_tokens": b.get("max_gen_len")}
        return {"messages": [{"role": "user", "content": prompt}], **b}, params, "llm"
    if family == "mistral":
        params = {"temperature": b.get("temperature"), "max_tokens": b.get("max_tokens"), "stop": as_list(b.get("stop"))}
        if "messages" in b:
            return redact_binary(b), params, "chat"
        prompt = b.pop("prompt", None)
        return {"messages": [{"role": "user", "content": prompt}], **b}, params, "llm"
    if family == "cohere":
        params = {
            "temperature": b.get("temperature"),
            "max_tokens": b.get("max_tokens"),
            "stop": as_list(b.get("stop_sequences")),
        }
        if "message" in b:
            history = [
                {"role": _cohere_role(m.get("role")), "content": m.get("message")}
                for m in (b.pop("chat_history", None) or [])
                if isinstance(m, dict)
            ]
            messages = _prepend_system(history, b.pop("preamble", None))
            messages.append({"role": "user", "content": b.pop("message")})
            return {"messages": messages, **b}, params, "chat"
        prompt = b.pop("prompt", None)
        return {"messages": [{"role": "user", "content": prompt}], **b}, params, "llm"
    if family == "openai-chat" or "messages" in b:
        params = {
            "temperature": b.get("temperature"),
            "max_tokens": b.get("max_tokens", b.get("max_completion_tokens")),
            "stop": as_list(b.get("stop")),
        }
        return redact_binary(b), params, "chat"
    if "prompt" in b:
        prompt = b.pop("prompt")
        return {"messages": [{"role": "user", "content": prompt}], **b}, {}, "llm"
    return {"body": redact_binary(b)}, {}, "chat"


def _summarize_vectors(body: Any) -> Any:
    if not isinstance(body, dict):
        return body
    out = dict(body)
    if isinstance(out.get("embedding"), list):
        out["embedding"] = {"dims": len(out["embedding"])}
    emb = out.get("embeddings")
    if isinstance(emb, list):
        out["embeddings"] = [{"dims": len(e)} if isinstance(e, list) else e for e in emb]
    elif isinstance(emb, dict):
        out["embeddings"] = {k: [{"dims": len(e)} for e in v] if isinstance(v, list) else v for k, v in emb.items()}
    return out


def _openai_message(choice: dict) -> tuple[list, Any]:
    message = choice.get("message") or {}
    content: list = []
    reasoning = message.get("reasoning_content") or message.get("reasoning")
    if reasoning:
        content.append({"type": "thinking", "thinking": reasoning})
    if message.get("content"):
        text = message["content"]
        content.append(text_block(text) if isinstance(text, str) else {"type": "content", "content": text})
    for call in message.get("tool_calls") or []:
        fn = call.get("function") or {}
        content.append(
            {"type": "tool_use", "id": call.get("id"), "name": fn.get("name"), "input": parse_json_maybe(fn.get("arguments"))}
        )
    return content, choice.get("finish_reason") or choice.get("stop_reason")


def openai_usage(usage: Any) -> Optional[dict]:
    """OpenAI-style usage: ``prompt_tokens`` already includes cached tokens."""
    if not isinstance(usage, dict):
        return None
    details = usage.get("prompt_tokens_details") or {}
    cached = details.get("cached_tokens") if isinstance(details, dict) else None
    out_details = usage.get("completion_tokens_details") or {}
    reasoning = out_details.get("reasoning_tokens") if isinstance(out_details, dict) else None
    prompt = num(usage.get("prompt_tokens", usage.get("input_tokens")))
    return make_usage(
        uncached_input=prompt - num(cached),
        output=usage.get("completion_tokens", usage.get("output_tokens")),
        cache_read=cached,
        reasoning=reasoning,
    )


def invoke_response(family: str, body: Any, model_id: Any, request_id: Any = None) -> dict:
    """Canonical outputs for an InvokeModel response body (``usage`` may be ``None``)."""
    if not isinstance(body, dict):
        return {"message": None, "usage": None, "raw": body}
    raw = _summarize_vectors(body)
    if family == "anthropic":
        out = anthropic_outputs(body, model_id)
        out["raw"] = raw
        return out
    content: list = []
    stop: Any = None
    usage: Optional[dict] = None
    extra: dict = {}
    if family == "amazon-nova" or "output" in body and isinstance(body.get("output"), dict):
        msg = (body.get("output") or {}).get("message") or {}
        content = [converse_block(b) for b in msg.get("content") or []]
        stop = body.get("stopReason")
        usage = converse_usage(body.get("usage"))
    elif family == "amazon-titan":
        results = body.get("results") or []
        content = [text_block(r.get("outputText", "")) for r in results]
        stop = results[0].get("completionReason") if results else None
        usage = make_usage(
            uncached_input=body.get("inputTextTokenCount"), output=sum(num(r.get("tokenCount")) for r in results)
        )
    elif family == "amazon-titan-embed":
        usage = make_usage(uncached_input=body.get("inputTextTokenCount"))
        extra["embeddings"] = raw.get("embedding")
    elif family == "cohere-embed":
        extra["embeddings"] = raw.get("embeddings")
    elif family == "meta":
        content = [text_block(body.get("generation", ""))]
        stop = body.get("stop_reason")
        if "prompt_token_count" in body or "generation_token_count" in body:
            usage = make_usage(uncached_input=body.get("prompt_token_count"), output=body.get("generation_token_count"))
    elif family == "cohere" and ("text" in body or "generations" in body):
        if "text" in body:
            content = [text_block(body.get("text", ""))]
            for call in body.get("tool_calls") or []:
                content.append({"type": "tool_use", "id": None, "name": call.get("name"), "input": call.get("parameters")})
            stop = body.get("finish_reason")
        else:
            gens = body.get("generations") or []
            content = [text_block(g.get("text", "")) for g in gens]
            stop = gens[0].get("finish_reason") if gens else None
        billed = (body.get("meta") or {}).get("billed_units") or {}
        if billed:
            usage = make_usage(uncached_input=billed.get("input_tokens"), output=billed.get("output_tokens"))
    elif "choices" in body:
        choices = body.get("choices") or []
        if choices:
            content, stop = _openai_message(choices[0])
        usage = openai_usage(body.get("usage"))
    elif family == "mistral" and "outputs" in body:
        outs = body.get("outputs") or []
        content = [text_block(o.get("text", "")) for o in outs]
        stop = outs[0].get("stop_reason") if outs else None
    else:
        return {"message": None, "usage": None, "raw": raw}
    out: dict = {"usage": usage, "raw": raw}
    if family not in ("amazon-titan-embed", "cohere-embed"):
        out["message"] = canonical_message(content, stop_reason=stop, model=model_id, id=request_id)
    out.update(extra)
    return out


class InvokeStreamAccumulator:
    """Reduces ``invoke_model_with_response_stream`` chunks for any model family."""

    def __init__(self, family: str) -> None:
        self.family = family
        self.anthropic = AnthropicAccumulator() if family == "anthropic" else None
        self.converse = ConverseStreamAccumulator() if family == "amazon-nova" else None
        self.text: list[str] = []
        self.thinking: list[str] = []
        self.tool_calls: dict[int, dict] = {}
        self.stop_reason: Any = None
        self.usage: Optional[dict] = None
        self.metrics: Optional[dict] = None
        self.chunks = 0
        self.error: Optional[BedrockStreamError] = None

    def add_event(self, event: Any) -> Optional[str]:
        """One EventStream event: ``{"chunk": {"bytes": ...}}`` or an exception event."""
        if not isinstance(event, dict):
            return None
        for key, value in event.items():
            if key.endswith("Exception") and self.error is None:
                message = (value or {}).get("message", "") if isinstance(value, dict) else str(value)
                self.error = BedrockStreamError(key, message)
        chunk = event.get("chunk")
        if not isinstance(chunk, dict) or "bytes" not in chunk:
            return None
        data = decode_body(chunk["bytes"])
        if not isinstance(data, dict):
            return None
        self.chunks += 1
        return self.add(data)

    def add(self, data: dict) -> Optional[str]:
        metrics = data.get("amazon-bedrock-invocationMetrics")
        if isinstance(metrics, dict):
            self.metrics = metrics
        if self.anthropic is not None:
            return self.anthropic.add(data)
        if self.converse is not None:
            return self.converse.add(data)
        delta: Optional[str] = None
        if "outputText" in data:  # Titan
            delta = data.get("outputText")
            self.stop_reason = data.get("completionReason") or self.stop_reason
            if "inputTextTokenCount" in data or "totalOutputTextTokenCount" in data:
                self.usage = make_usage(
                    uncached_input=data.get("inputTextTokenCount", (self.usage or {}).get("input_tokens")),
                    output=data.get("totalOutputTextTokenCount"),
                )
        elif "generation" in data:  # Meta Llama
            delta = data.get("generation")
            self.stop_reason = data.get("stop_reason") or self.stop_reason
            if data.get("generation_token_count") is not None:
                prompt = data.get("prompt_token_count")
                if prompt is None and self.usage:
                    prompt = self.usage.get("input_tokens")
                self.usage = make_usage(uncached_input=prompt, output=data.get("generation_token_count"))
        elif "choices" in data:  # OpenAI-style and Mistral chat
            for choice in data.get("choices") or []:
                d = choice.get("delta") or choice.get("message") or {}
                piece = d.get("content")
                if piece:
                    delta = (delta or "") + piece
                reasoning = d.get("reasoning_content") or d.get("reasoning")
                if reasoning:
                    self.thinking.append(reasoning)
                for call in d.get("tool_calls") or []:
                    idx = call.get("index", 0)
                    entry = self.tool_calls.setdefault(idx, {"id": None, "name": "", "arguments": ""})
                    entry["id"] = entry["id"] or call.get("id")
                    fn = call.get("function") or {}
                    entry["name"] += fn.get("name") or ""
                    entry["arguments"] += fn.get("arguments") or ""
                stop = choice.get("finish_reason") or choice.get("stop_reason")
                if stop:
                    self.stop_reason = stop
            if data.get("usage"):
                self.usage = openai_usage(data["usage"])
        elif "outputs" in data:  # Mistral text completion
            for out in data.get("outputs") or []:
                delta = (delta or "") + (out.get("text") or "")
                self.stop_reason = out.get("stop_reason") or self.stop_reason
        elif "text" in data or "is_finished" in data:  # Cohere Command
            if data.get("event_type", "text-generation") == "text-generation" and "text" in data:
                delta = data.get("text")
            self.stop_reason = data.get("finish_reason") or self.stop_reason
        elif "generations" in data:
            for gen in data.get("generations") or []:
                delta = (delta or "") + (gen.get("text") or "")
                self.stop_reason = gen.get("finish_reason") or self.stop_reason
        if delta:
            self.text.append(delta)
        return delta

    def result(self, model_id: Any, request_id: Any = None) -> tuple[dict, dict]:
        md: dict = {"bedrock_stream_chunks": self.chunks}
        metrics_usage = None
        if self.metrics:
            md.update(
                {
                    "bedrock_latency_ms": self.metrics.get("invocationLatency"),
                    "bedrock_first_byte_latency_ms": self.metrics.get("firstByteLatency"),
                }
            )
            metrics_usage = make_usage(
                uncached_input=self.metrics.get("inputTokenCount"),
                output=self.metrics.get("outputTokenCount"),
                cache_read=self.metrics.get("cacheReadInputTokenCount"),
                cache_creation=self.metrics.get("cacheWriteInputTokenCount"),
            )
        if self.anthropic is not None:
            out = self.anthropic.result(model_id) or {"message": None, "usage": None}
            if out.get("message"):
                out["message"]["id"] = out["message"].get("id") or request_id
        elif self.converse is not None:
            out, cmd = self.converse.result(model_id, request_id)
            md.update({k: v for k, v in cmd.items() if v is not None})
        else:
            content: list = []
            if self.thinking:
                content.append({"type": "thinking", "thinking": "".join(self.thinking)})
            if self.text or not self.tool_calls:
                content.append(text_block("".join(self.text)))
            for idx in sorted(self.tool_calls):
                call = self.tool_calls[idx]
                content.append(
                    {"type": "tool_use", "id": call["id"], "name": call["name"], "input": parse_json_maybe(call["arguments"])}
                )
            out = {
                "message": canonical_message(content, stop_reason=self.stop_reason, model=model_id, id=request_id),
                "usage": self.usage,
            }
        if out.get("usage") is None and metrics_usage is not None:
            out["usage"] = metrics_usage
        if self.metrics:
            out["invocation_metrics"] = self.metrics
        md["bedrock_stop_reason"] = (out.get("message") or {}).get("stop_reason")
        return out, md

# Copyright 2026 Chris Lindeman
# SPDX-License-Identifier: Apache-2.0

"""``wrap_bedrock``: trace a boto3 ``bedrock-runtime`` client.

Patches the client instance (not the class): ``converse``, ``converse_stream``,
``invoke_model`` and ``invoke_model_with_response_stream``. Each call becomes
an ``llm`` run (``embedding`` for embedding models) with
``provider="amazon_bedrock"``. The caller gets the provider's own response
back unchanged, except that streams are proxied and the ``invoke_model`` body
is a re-readable in-memory body.
"""

from __future__ import annotations

import functools
import io
from typing import Any, Callable, Iterator, Optional

from lindeman_trace.capture import RecordedStream
from lindeman_trace.wrappers._bedrock_formats import (
    ConverseStreamAccumulator,
    InvokeStreamAccumulator,
    converse_inputs,
    converse_params,
    converse_outputs,
    decode_body,
    header_usage,
    invoke_request,
    invoke_response,
    model_family,
    model_metadata,
    response_metadata,
)
from lindeman_trace.wrappers._common import LLMCall, redact_binary, safe


class ReplayableBody(io.BytesIO):
    """In-memory stand-in for botocore's read-once ``StreamingBody``.

    ``read()``, ``iter_lines()`` and ``iter_chunks()`` behave like the original;
    ``seek(0)`` makes it readable again and ``close()`` keeps the bytes.
    """

    def iter_chunks(self, chunk_size: int = 1024) -> Iterator[bytes]:
        while True:
            chunk = self.read(chunk_size)
            if not chunk:
                return
            yield chunk

    def iter_lines(self, chunk_size: int = 1024, keepends: bool = False) -> Iterator[bytes]:
        pending = b""
        for chunk in self.iter_chunks(chunk_size):
            lines = (pending + chunk).splitlines(True)
            for line in lines[:-1]:
                yield line if keepends else line.splitlines()[0]
            pending = lines[-1] if lines else b""
        if pending:
            yield pending if keepends else pending.splitlines()[0]

    def close(self) -> None:  # keep the bytes so the body can be re-read
        self.seek(0)

    def set_socket_timeout(self, timeout: Any) -> None:
        return None


def _region(client: Any) -> Optional[str]:
    return getattr(getattr(client, "meta", None), "region_name", None)


def _wrap_converse(original: Callable, region: Optional[str], run_options: Optional[dict]) -> Callable:
    @functools.wraps(original)
    def converse(*args: Any, **kwargs: Any) -> Any:
        model_id = kwargs.get("modelId")
        md = {**model_metadata(model_id, region), **(safe(converse_params, kwargs, default={}) or {})}
        inputs = safe(converse_inputs, kwargs, default=None) or redact_binary(dict(kwargs))
        call = LLMCall(name="bedrock.converse", inputs=inputs, metadata=md, run_options=run_options)
        try:
            resp = original(*args, **kwargs)
        except BaseException as exc:
            call.end(error=exc)
            raise
        shaped = safe(converse_outputs, resp, model_id, default=None)
        if shaped is None:
            call.end(outputs={"output": redact_binary(resp)})
        else:
            outputs, extra_md = shaped
            call.add_metadata(extra_md)
            call.end(outputs=outputs)
        return resp

    return converse


def _wrap_converse_stream(original: Callable, region: Optional[str], run_options: Optional[dict]) -> Callable:
    @functools.wraps(original)
    def converse_stream(*args: Any, **kwargs: Any) -> Any:
        model_id = kwargs.get("modelId")
        md = {**model_metadata(model_id, region), **(safe(converse_params, kwargs, default={}) or {})}
        inputs = safe(converse_inputs, kwargs, default=None) or redact_binary(dict(kwargs))
        inputs["stream"] = True
        call = LLMCall(name="bedrock.converse_stream", inputs=inputs, metadata=md, run_options=run_options)
        try:
            resp = original(*args, **kwargs)
        except BaseException as exc:
            call.end(error=exc)
            raise
        meta = safe(response_metadata, resp, default={}) or {}
        call.add_metadata(meta)
        inner = resp.get("stream") if isinstance(resp, dict) else None
        if inner is None:
            call.end(outputs={"output": None})
            return resp
        acc = ConverseStreamAccumulator()

        def on_item(event: Any) -> None:
            call.token(acc.add(event))

        def on_finish(error: Optional[BaseException]) -> None:
            shaped = safe(acc.result, model_id, meta.get("bedrock_request_id"), default=None)
            outputs = None
            if shaped is not None:
                outputs, extra_md = shaped
                call.add_metadata(extra_md)
            call.end(outputs=outputs if outputs is not None else {"output": None}, error=error or acc.error)

        # Replace only the inner event stream; the response dict stays the caller's.
        resp["stream"] = RecordedStream(inner, on_item, on_finish)
        return resp

    return converse_stream


def _invoke_setup(kwargs: dict, region: Optional[str]) -> tuple[Any, str, dict, dict, str]:
    body = kwargs.get("body")
    if hasattr(body, "read"):
        body = body.read()
        kwargs["body"] = body
    model_id = kwargs.get("modelId")
    family = model_family(model_id)
    decoded = decode_body(body)
    inputs, params, model_type = safe(invoke_request, family, decoded, default=None) or ({"body": decoded}, {}, "chat")
    md = {**model_metadata(model_id, region), **params, "model_type": model_type}
    md["bedrock_guardrail_id"] = kwargs.get("guardrailIdentifier")
    md["bedrock_guardrail_version"] = kwargs.get("guardrailVersion")
    md["bedrock_performance_tier"] = kwargs.get("performanceConfigLatency")
    run_kind = "embedding" if model_type == "embedding" else "llm"
    return model_id, family, inputs, md, run_kind


def _wrap_invoke_model(original: Callable, region: Optional[str], run_options: Optional[dict]) -> Callable:
    @functools.wraps(original)
    def invoke_model(*args: Any, **kwargs: Any) -> Any:
        model_id, family, inputs, md, run_kind = _invoke_setup(kwargs, region)
        call = LLMCall(name="bedrock.invoke_model", inputs=inputs, metadata=md, run_options=run_options, kind=run_kind)
        try:
            resp = original(*args, **kwargs)
        except BaseException as exc:
            call.end(error=exc)
            raise
        data = b""
        body = resp.get("body") if isinstance(resp, dict) else None
        if body is not None and hasattr(body, "read"):
            data = body.read()
            if isinstance(data, str):
                data = data.encode("utf-8")
            resp["body"] = ReplayableBody(data)
        meta = safe(response_metadata, resp, default={}) or {}
        usage_from_headers, header_md = safe(header_usage, resp, default=(None, {})) or (None, {})
        call.add_metadata({**meta, **header_md})
        decoded = decode_body(data)
        outputs = safe(invoke_response, family, decoded, model_id, meta.get("bedrock_request_id"), default=None)
        if outputs is None:
            outputs = {"raw": decoded, "usage": None}
        if outputs.get("usage") is None and usage_from_headers is not None:
            outputs["usage"] = usage_from_headers
        if isinstance(decoded, dict) and decoded.get("amazon-bedrock-guardrailAction"):
            call.add_metadata({"bedrock_guardrail_action": decoded["amazon-bedrock-guardrailAction"]})
        message = outputs.get("message") or {}
        call.add_metadata({"bedrock_stop_reason": message.get("stop_reason")})
        call.end(outputs=outputs)
        return resp

    return invoke_model


def _wrap_invoke_stream(original: Callable, region: Optional[str], run_options: Optional[dict]) -> Callable:
    @functools.wraps(original)
    def invoke_model_with_response_stream(*args: Any, **kwargs: Any) -> Any:
        model_id, family, inputs, md, run_kind = _invoke_setup(kwargs, region)
        inputs = dict(inputs)
        inputs["stream"] = True
        call = LLMCall(name="bedrock.invoke_model_with_response_stream", inputs=inputs, metadata=md, run_options=run_options, kind=run_kind)
        try:
            resp = original(*args, **kwargs)
        except BaseException as exc:
            call.end(error=exc)
            raise
        meta = safe(response_metadata, resp, default={}) or {}
        call.add_metadata(meta)
        inner = resp.get("body") if isinstance(resp, dict) else None
        if inner is None:
            call.end(outputs={"output": None})
            return resp
        acc = InvokeStreamAccumulator(family)

        def on_item(event: Any) -> None:
            call.token(acc.add_event(event))

        def on_finish(error: Optional[BaseException]) -> None:
            shaped = safe(acc.result, model_id, meta.get("bedrock_request_id"), default=None)
            outputs = None
            if shaped is not None:
                outputs, extra_md = shaped
                call.add_metadata(extra_md)
            call.end(outputs=outputs if outputs is not None else {"output": None}, error=error or acc.error)

        resp["body"] = RecordedStream(inner, on_item, on_finish)
        return resp

    return invoke_model_with_response_stream


_METHODS = {
    "converse": _wrap_converse,
    "converse_stream": _wrap_converse_stream,
    "invoke_model": _wrap_invoke_model,
    "invoke_model_with_response_stream": _wrap_invoke_stream,
}


def wrap_bedrock(client: Any, *, run_options: Optional[dict] = None) -> Any:
    """Trace a boto3 ``bedrock-runtime`` client in place and return it.

    ``run_options`` may hold ``metadata``, ``tags``, ``ledger`` (a lindeman-trace
    ``Ledger``) and ``project``. Wrapping twice is a no-op.
    """
    if getattr(client, "_lindeman_trace_wrapped", False):
        return client
    region = _region(client)
    for method, factory in _METHODS.items():
        original = getattr(client, method, None)
        if callable(original):
            setattr(client, method, factory(original, region, run_options))
    try:
        client._lindeman_trace_wrapped = True
    except AttributeError:  # pragma: no cover - slotted objects
        pass
    return client


def unwrap_bedrock(client: Any) -> Any:
    """Restore the original methods of a client wrapped by :func:`wrap_bedrock`."""
    for method in _METHODS:
        current = client.__dict__.get(method) if hasattr(client, "__dict__") else None
        if current is not None and hasattr(current, "__wrapped__"):
            delattr(client, method)
    if hasattr(client, "__dict__"):
        client.__dict__.pop("_lindeman_trace_wrapped", None)
    return client

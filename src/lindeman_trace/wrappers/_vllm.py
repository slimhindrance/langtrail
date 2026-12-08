# Copyright 2026 Chris Lindeman
# SPDX-License-Identifier: Apache-2.0

"""``wrap_vllm``: trace offline inference with ``vllm.LLM`` (``generate`` and ``chat``).

Run layout: a call with one prompt (or one conversation) is a single ``llm``
run. A batched call is a ``chain`` run named ``vLLMBatch`` with one ``llm``
child per prompt, whether or not a parent run is active (the batch run is a
child of the active run when there is one). Child start/end times come from
``RequestOutput.metrics`` when vLLM reports them.

For a vLLM *server*, use ``wrap_openai_compatible(client, provider="vllm")``.
"""

from __future__ import annotations

import datetime as dt
import functools
import inspect
from typing import Any, Callable, Optional

from lindeman_trace.wrappers._common import LLMCall, as_list, canonical_message, make_usage, safe, text_block, to_dict

PROVIDER = "vllm"
_SAMPLING_FIELDS = ("temperature", "top_p", "top_k", "max_tokens", "n", "stop", "seed", "presence_penalty", "frequency_penalty")


def _model_name(llm: Any) -> Optional[str]:
    for path in (("llm_engine", "model_config", "model"), ("model_config", "model"), ("model",)):
        obj = llm
        for attr in path:
            obj = getattr(obj, attr, None)
            if obj is None:
                break
        if isinstance(obj, str):
            return obj
    return None


def sampling_dict(params: Any) -> dict:
    if params is None:
        return {}
    if isinstance(params, dict):
        data = params
    else:
        data = {f: getattr(params, f, None) for f in _SAMPLING_FIELDS}
    return {k: to_dict(v) for k, v in data.items() if k in _SAMPLING_FIELDS and v is not None}


def _params_from_sampling(sp: dict) -> dict:
    return {
        "temperature": sp.get("temperature"),
        "max_tokens": sp.get("max_tokens"),
        "stop": as_list(sp.get("stop")) or None,
    }


def _prompt_input(prompt: Any) -> dict:
    if isinstance(prompt, str):
        return {"messages": [{"role": "user", "content": prompt}]}
    if isinstance(prompt, dict):
        out: dict = {}
        if "prompt" in prompt:
            out["messages"] = [{"role": "user", "content": prompt["prompt"]}]
        if "prompt_token_ids" in prompt:
            out["prompt_token_ids"] = {"tokens": len(prompt["prompt_token_ids"] or [])}
        return out or {"prompt": to_dict(prompt)}
    return {"prompt": to_dict(prompt)}


def _conversation_input(conversation: Any) -> dict:
    return {"messages": to_dict(list(conversation or []))}


def _metrics(output: Any) -> dict:
    metrics = getattr(output, "metrics", None)
    if metrics is None and isinstance(output, dict):
        metrics = output.get("metrics")
    if metrics is None:
        return {}
    get = (lambda k: metrics.get(k)) if isinstance(metrics, dict) else (lambda k: getattr(metrics, k, None))
    return {
        k: get(k)
        for k in ("arrival_time", "first_scheduled_time", "first_token_time", "last_token_time", "finished_time", "time_in_queue")
        if isinstance(get(k), (int, float))
    }


def _ts(value: Optional[float]) -> Optional[dt.datetime]:
    return dt.datetime.fromtimestamp(value, dt.timezone.utc) if isinstance(value, (int, float)) else None


def request_output_record(output: Any, model: Optional[str]) -> tuple[dict, dict, Optional[dt.datetime], Optional[dt.datetime]]:
    """``(outputs, metadata, start, end)`` for one ``RequestOutput``."""
    get = (lambda k, d=None: output.get(k, d)) if isinstance(output, dict) else (lambda k, d=None: getattr(output, k, d))
    completions = list(get("outputs", []) or [])
    prompt_ids = get("prompt_token_ids") or []
    out_tokens = 0
    items = []
    for c in completions:
        cget = (lambda k, d=None, c=c: c.get(k, d)) if isinstance(c, dict) else (lambda k, d=None, c=c: getattr(c, k, d))
        n_tokens = len(cget("token_ids") or [])
        out_tokens += n_tokens
        items.append(
            {
                "index": cget("index", 0),
                "text": cget("text", ""),
                "finish_reason": cget("finish_reason"),
                "stop_reason": to_dict(cget("stop_reason")),
                "output_tokens": n_tokens,
                "cumulative_logprob": cget("cumulative_logprob"),
            }
        )
    first = items[0] if items else {}
    usage = make_usage(uncached_input=len(prompt_ids), output=out_tokens)
    outputs: dict = {
        "message": canonical_message(
            [text_block(first.get("text", ""))], stop_reason=first.get("finish_reason"), model=model, id=get("request_id")
        ),
        "usage": usage,
    }
    if len(items) > 1:
        outputs["completions"] = items
    metrics = _metrics(output)
    md: dict = {"finish_reason": first.get("finish_reason"), "vllm_request_id": get("request_id")}
    if metrics:
        md["vllm_metrics"] = metrics
        arrival, first_tok = metrics.get("arrival_time"), metrics.get("first_token_time")
        finished = metrics.get("finished_time") or metrics.get("last_token_time")
        if arrival is not None and first_tok is not None:
            md["time_to_first_token_ms"] = round((first_tok - arrival) * 1000, 3)
        if first_tok is not None and finished is not None and finished > first_tok and out_tokens:
            md["tokens_per_second"] = round(out_tokens / (finished - first_tok), 2)
        if arrival is not None and finished is not None:
            md["latency_ms"] = round((finished - arrival) * 1000, 3)
        return outputs, md, _ts(arrival), _ts(finished)
    return outputs, md, None, None


def _bind(original: Callable, args: tuple, kwargs: dict) -> dict:
    try:
        bound = inspect.signature(original).bind_partial(*args, **kwargs)
        params = dict(bound.arguments)
    except (TypeError, ValueError):
        params = dict(kwargs)
        if args:
            params["_args"] = list(args)
    params.pop("self", None)
    return params


def _batch(kind: str, params: dict) -> tuple[list, bool]:
    """Split the request into per-prompt items; return ``(items, was_batched)``."""
    if kind == "chat":
        messages = params.get("messages")
        if messages is None and params.get("_args"):
            messages = params["_args"][0]
        messages = list(messages or [])
        if messages and isinstance(messages[0], (list, tuple)):
            return [_conversation_input(c) for c in messages], True
        return [_conversation_input(messages)], False
    prompts = params.get("prompts")
    if prompts is None and params.get("_args"):
        prompts = params["_args"][0]
    if prompts is None and params.get("prompt_token_ids") is not None:
        ids = params["prompt_token_ids"]
        prompts = [{"prompt_token_ids": i} for i in ids] if ids and isinstance(ids[0], list) else [{"prompt_token_ids": ids}]
    if isinstance(prompts, (str, dict)):
        return [_prompt_input(prompts)], False
    prompts = list(prompts or [])
    return [_prompt_input(p) for p in prompts], len(prompts) > 1


def _sampling_for(params: dict, index: int) -> dict:
    sp = params.get("sampling_params")
    if isinstance(sp, (list, tuple)):
        sp = sp[index] if index < len(sp) else None
    return sampling_dict(sp)


def _make_wrapper(kind: str, original: Callable, llm: Any, run_options: Optional[dict]) -> Callable:
    model = _model_name(llm)

    def base_md(sp: dict) -> dict:
        return {
            "provider": PROVIDER,
            "model": model,
            "model_type": "chat" if kind == "chat" else "llm",
            **_params_from_sampling(sp),
            "sampling_params": sp or None,
        }

    @functools.wraps(original)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        params = _bind(original, args, kwargs)
        items, batched = safe(_batch, kind, params, default=([], False)) or ([], False)
        if not batched:
            sp = _sampling_for(params, 0)
            inputs = (items[0] if items else {}) | ({"sampling_params": sp} if sp else {})
            call = LLMCall(name=f"vllm.{kind}", inputs=inputs, metadata=base_md(sp), run_options=run_options)
            try:
                results = original(*args, **kwargs)
            except BaseException as exc:
                call.end(error=exc)
                raise
            shaped = safe(request_output_record, (list(results) or [None])[0], model, default=None) if results else None
            if shaped is None:
                call.end(outputs={"output": to_dict(results)})
            else:
                outputs, md, _, _ = shaped
                call.add_metadata(md)
                call.end(outputs=outputs)
            return results

        batch = LLMCall(
            name="vllm.batch",
            inputs={"prompts": len(items), "sampling_params": _sampling_for(params, 0) or None},
            metadata={"provider": PROVIDER, "model": model, "vllm_batch_size": len(items)},
            run_options=run_options,
            kind="chain",
        )
        try:
            results = original(*args, **kwargs)
        except BaseException as exc:
            batch.end(error=exc)
            raise
        parent = batch.run
        container = batch.container
        totals = {"input_tokens": 0, "output_tokens": 0}
        for i, output in enumerate(list(results or [])):
            shaped = safe(request_output_record, output, model, default=None)
            if shaped is None or parent is None:
                continue
            outputs, md, start, end = shaped
            sp = _sampling_for(params, i)
            child = parent.child(
                name=f"vllm.{kind}",
                kind="llm",
                inputs=(items[i] if i < len(items) else {}) | ({"sampling_params": sp} if sp else {}),
                start_time=start or parent.start_time,
                end_time=end,
                tags=list(parent.tags),
                extra={"metadata": {**{k: v for k, v in base_md(sp).items() if v is not None}, **md, "method": "wrapper"}},
            )
            child.outputs = outputs
            child.metadata["usage"] = outputs["usage"]
            if child.end_time is None:
                child.end()
            totals["input_tokens"] += outputs["usage"]["input_tokens"]
            totals["output_tokens"] += outputs["usage"]["output_tokens"]
            if container is not None and container.write:
                try:
                    child.start_record()
                except Exception:  # pragma: no cover - logged by the client
                    pass
        batch.end(outputs={"completions": len(list(results or [])), "token_totals": totals})
        return results

    return wrapper


def wrap_vllm(llm: Any, *, run_options: Optional[dict] = None) -> Any:
    """Trace ``llm.generate`` and ``llm.chat`` of a ``vllm.LLM`` instance in place."""
    if getattr(llm, "_lindeman_trace_wrapped", False):
        return llm
    for kind in ("generate", "chat"):
        original = getattr(llm, kind, None)
        if callable(original):
            setattr(llm, kind, _make_wrapper(kind, original, llm, run_options))
    try:
        llm._lindeman_trace_wrapped = True
    except AttributeError:  # pragma: no cover
        pass
    return llm

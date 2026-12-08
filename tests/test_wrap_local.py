# Copyright 2026 Chris Lindeman
# SPDX-License-Identifier: Apache-2.0

"""Ollama, OpenAI-compatible, LiteLLM, vLLM and Anthropic wrappers against fakes. No server is contacted."""

import datetime as dt
import types
from dataclasses import dataclass, field

import pytest

from lindeman_trace import record
from lindeman_trace.integrations.litellm import LindemanTraceCallback
from lindeman_trace.wrappers import wrap_anthropic, wrap_litellm, wrap_ollama, wrap_openai_compatible, wrap_vllm
from tests.helpers import all_runs, by_name


# =================================================================== Ollama
class FakeResponse(dict):
    """Ollama responses are pydantic models that are both iterable and dict-like."""

    def model_dump(self, **_):
        return dict(self)

    def __iter__(self):  # pydantic BaseModel iterates over (field, value) pairs
        return iter(self.items())


CHAT_DONE = {
    "model": "llama3.2:3b",
    "created_at": "2026-01-01T00:00:00Z",
    "message": {
        "role": "assistant",
        "content": "It is sunny.",
        "thinking": "User wants weather.",
        "tool_calls": [{"function": {"name": "get_weather", "arguments": {"city": "Cork"}}}],
    },
    "done": True,
    "done_reason": "stop",
    "total_duration": 2_000_000_000,
    "load_duration": 100_000_000,
    "prompt_eval_count": 30,
    "prompt_eval_duration": 300_000_000,
    "eval_count": 50,
    "eval_duration": 1_000_000_000,
}


class FakeHttp:
    base_url = "http://127.0.0.1:11434"


class FakeOllama:
    def __init__(self):
        self._client = FakeHttp()
        self.seen = []

    def chat(self, model="", messages=None, *, tools=None, stream=False, think=None, format=None, options=None, keep_alive=None):
        self.seen.append(("chat", messages))
        if stream:
            return iter(
                [
                    FakeResponse(model=model, message={"role": "assistant", "content": "", "thinking": "hm"}, done=False),
                    FakeResponse(model=model, message={"role": "assistant", "content": "Hel"}, done=False),
                    FakeResponse(model=model, message={"role": "assistant", "content": "lo"}, done=False),
                    FakeResponse({**CHAT_DONE, "message": {"role": "assistant", "content": ""}}),
                ]
            )
        return FakeResponse(CHAT_DONE)

    def generate(self, model="", prompt="", suffix=None, *, system=None, stream=False, context=None, options=None, keep_alive=None, images=None):
        return FakeResponse(
            model=model, response="Generated", done=True, done_reason="length", context=[1, 2, 3],
            prompt_eval_count=4, eval_count=8, eval_duration=400_000_000, total_duration=500_000_000,
        )

    def embed(self, model="", input="", truncate=None, options=None, keep_alive=None):
        return FakeResponse(model=model, embeddings=[[0.1] * 768, [0.2] * 768], prompt_eval_count=12, total_duration=10_000_000)

    def embeddings(self, model="", prompt="", options=None, keep_alive=None):
        return FakeResponse(embedding=[0.3] * 384)


class FakeAsyncOllama(FakeOllama):
    async def chat(self, model="", messages=None, *, stream=False, options=None, keep_alive=None):
        if stream:
            async def gen():
                yield FakeResponse(model=model, message={"role": "assistant", "content": "A"}, done=False)
                yield FakeResponse({**CHAT_DONE, "message": {"role": "assistant", "content": "B"}})

            return gen()
        return FakeResponse(CHAT_DONE)


def test_ollama_chat(ledger):
    ol = wrap_ollama(FakeOllama())
    resp = ol.chat(
        model="llama3.2:3b",
        messages=[{"role": "user", "content": "Weather?", "images": [b"\x89PNG..."]}],
        options={"temperature": 0.1, "num_predict": 64},
        keep_alive="5m",
        think=True,
    )
    assert resp["done_reason"] == "stop"
    run = by_name(ledger, "ollama.chat")
    md = run.metadata
    assert md["provider"] == "ollama" and md["model"] == "llama3.2:3b"
    assert md["temperature"] == 0.1 and md["max_tokens"] == 64
    assert md["ollama_keep_alive"] == "5m" and md["ollama_think"] is True
    assert md["ollama_host"] == "http://127.0.0.1:11434"
    assert md["ollama_total_duration_ns"] == 2_000_000_000
    assert md["ollama_load_duration_ns"] == 100_000_000
    assert md["ollama_prompt_eval_duration_ns"] == 300_000_000
    assert md["ollama_eval_duration_ns"] == 1_000_000_000
    assert md["tokens_per_second"] == 50.0 and md["prompt_tokens_per_second"] == 100.0
    assert md["latency_ms"] == 2000.0 and md["ollama_done_reason"] == "stop"
    assert run.outputs["usage"] == {"input_tokens": 30, "output_tokens": 50, "total_tokens": 80}
    content = run.outputs["message"]["content"]
    assert content[0] == {"type": "thinking", "thinking": "User wants weather."}
    assert content[1] == {"type": "text", "text": "It is sunny."}
    assert content[2]["name"] == "get_weather" and content[2]["input"] == {"city": "Cork"}
    assert run.inputs["messages"][0]["images"] == [{"omitted_image": True, "size": 7}]
    row = ledger.store.run_row(str(run.id))
    assert (row["provider"], row["model"], row["input_tokens"]) == ("ollama", "llama3.2:3b", 30)


def test_ollama_chat_stream(ledger):
    ol = wrap_ollama(FakeOllama())
    chunks = list(ol.chat(model="qwen3:8b", messages=[{"role": "user", "content": "hi"}], stream=True))
    assert len(chunks) == 4
    run = by_name(ledger, "ollama.chat")
    assert run.outputs["message"]["content"][:2] == [{"type": "thinking", "thinking": "hm"}, {"type": "text", "text": "Hello"}]
    assert run.outputs["usage"]["output_tokens"] == 50
    assert run.metadata["ollama_stream_chunks"] == 4
    assert run.metadata["tokens_per_second"] == 50.0
    assert [e["kwargs"]["token"] for e in run.events if e["name"] == "new_token"] == ["hm", "Hel", "lo"]


def test_ollama_generate_and_embeddings(ledger):
    ol = wrap_ollama(FakeOllama())
    ol.generate(model="llama3.2:3b", prompt="Write", system="You write.", context=[9, 9])
    ol.embed(model="nomic-embed-text", input=["a", "b"])
    ol.embeddings(model="all-minilm", prompt="c")
    gen = by_name(ledger, "ollama.generate")
    assert gen.inputs["messages"] == [{"role": "system", "content": "You write."}, {"role": "user", "content": "Write"}]
    assert gen.inputs["context"] == {"tokens": 2}
    assert gen.outputs["raw"]["context"] == {"tokens": 3}
    assert gen.metadata["tokens_per_second"] == 20.0
    embeds = {r.metadata["model"]: r for name in ("ollama.embed", "ollama.embeddings") for r in all_runs(ledger, name=name)}
    assert embeds["nomic-embed-text"].kind == "embedding"
    assert embeds["nomic-embed-text"].outputs["embeddings"] == [{"dims": 768}, {"dims": 768}]
    assert embeds["nomic-embed-text"].outputs["usage"]["input_tokens"] == 12
    assert embeds["all-minilm"].outputs["embeddings"] == [{"dims": 384}]


async def test_ollama_async_client(ledger):
    ol = wrap_ollama(FakeAsyncOllama())
    await ol.chat(model="m", messages=[])
    stream = await ol.chat(model="m", messages=[], stream=True)
    assert [c["message"]["content"] async for c in stream] == ["A", "B"]
    runs = all_runs(ledger, name="ollama.chat")
    assert len(runs) == 2
    streamed = [r for r in runs if r.metadata.get("ollama_stream_chunks")][0]
    assert streamed.outputs["message"]["content"] == [{"type": "text", "text": "AB"}]


def test_ollama_error(ledger):
    class Boom(FakeOllama):
        def chat(self, model="", messages=None, *, stream=False):
            raise ConnectionError("ollama not running")

    with pytest.raises(ConnectionError):
        wrap_ollama(Boom()).chat(model="m", messages=[])
    assert "ollama not running" in by_name(ledger, "ollama.chat").error


# ===================================================== OpenAI-compatible
def chat_completion(content="Hi!", reasoning=None, tool_calls=None, cached=None):
    msg = {"role": "assistant", "content": content}
    if reasoning:
        msg["reasoning_content"] = reasoning
    if tool_calls:
        msg["tool_calls"] = tool_calls
    usage = {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25}
    if cached is not None:
        usage["prompt_tokens_details"] = {"cached_tokens": cached}
    return FakeResponse(id="cmpl-1", model="Qwen/Qwen2.5-7B-Instruct", choices=[{"index": 0, "message": msg, "finish_reason": "stop"}], usage=usage)


def chunks():
    return [
        FakeResponse(id="c1", model="m", choices=[{"index": 0, "delta": {"role": "assistant", "reasoning_content": "think"}}]),
        FakeResponse(id="c1", model="m", choices=[{"index": 0, "delta": {"content": "Hel"}}]),
        FakeResponse(id="c1", model="m", choices=[{"index": 0, "delta": {"content": "lo"}}]),
        FakeResponse(id="c1", model="m", choices=[{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": "call_1", "function": {"name": "f", "arguments": '{"a":'}}]}}]),
        FakeResponse(id="c1", model="m", choices=[{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": "1}"}}]}, "finish_reason": "tool_calls"}]),
        FakeResponse(id="c1", model="m", choices=[], usage={"prompt_tokens": 9, "completion_tokens": 4}),
    ]


def make_openai(base_url, response_factory, is_async=False):
    if is_async:
        async def create(**kwargs):
            if kwargs.get("stream"):
                async def gen():
                    for c in chunks():
                        yield c
                return gen()
            return response_factory()
    else:
        def create(**kwargs):
            return iter(chunks()) if kwargs.get("stream") else response_factory()
    completions = types.SimpleNamespace(create=create)
    return types.SimpleNamespace(base_url=base_url, chat=types.SimpleNamespace(completions=completions))


def test_openai_compatible_vllm_server(ledger):
    c = wrap_openai_compatible(
        make_openai("http://gpu-box:8000/v1/", lambda: chat_completion(reasoning="r", cached=8)), provider="vllm"
    )
    c.chat.completions.create(model="Qwen/Qwen2.5-7B-Instruct", messages=[{"role": "user", "content": "hi"}], temperature=0.3, max_tokens=99, api_key=None)
    run = by_name(ledger, "openai_compatible.chat.completions")
    md = run.metadata
    assert md["provider"] == "vllm" and md["server_host"] == "gpu-box:8000"
    assert md["temperature"] == 0.3 and md["max_tokens"] == 99
    assert run.outputs["message"]["content"] == [{"type": "thinking", "thinking": "r"}, {"type": "text", "text": "Hi!"}]
    assert run.outputs["usage"] == {
        "input_tokens": 20, "output_tokens": 5, "total_tokens": 25, "input_token_details": {"cache_read": 8},
    }
    assert md["finish_reason"] == "stop"


def test_openai_compatible_default_provider_stream_and_llamacpp_timings(ledger):
    def with_timings():
        r = chat_completion()
        r["timings"] = {"predicted_per_second": 41.234, "prompt_per_second": 500}
        return r

    c = wrap_openai_compatible(make_openai("http://localhost:8080/v1", with_timings))
    c.chat.completions.create(model="local", messages=[])
    assert by_name(ledger, "openai_compatible.chat.completions").metadata["tokens_per_second"] == 41.23
    assert by_name(ledger, "openai_compatible.chat.completions").metadata["provider"] == "local"
    list(c.chat.completions.create(model="local", messages=[], stream=True))
    streamed = [r for r in all_runs(ledger, name="openai_compatible.chat.completions") if r.inputs.get("stream")][0]
    content = streamed.outputs["message"]["content"]
    assert content == [
        {"type": "thinking", "thinking": "think"},
        {"type": "text", "text": "Hello"},
        {"type": "tool_use", "id": "call_1", "name": "f", "input": {"a": 1}},
    ]
    assert streamed.outputs["message"]["stop_reason"] == "tool_calls"
    assert streamed.outputs["usage"]["input_tokens"] == 9


async def test_openai_compatible_async(ledger):
    c = wrap_openai_compatible(make_openai("http://localhost:1234/v1", chat_completion, is_async=True), provider="lmstudio")
    await c.chat.completions.create(model="m", messages=[])
    stream = await c.chat.completions.create(model="m", messages=[], stream=True)
    assert len([x async for x in stream]) == 6
    runs = all_runs(ledger, name="openai_compatible.chat.completions")
    assert {r.metadata["provider"] for r in runs} == {"lmstudio"}
    assert all(r.end_time for r in runs)


# ================================================================== LiteLLM
class FakeModelResponse(FakeResponse):
    def __init__(self, *args, hidden=None, **kwargs):
        super().__init__(*args, **kwargs)
        self._hidden_params = hidden or {}


def fake_litellm_module():
    def completion(model, messages=None, stream=False, **kwargs):
        if stream:
            return iter(
                [
                    FakeModelResponse(model=model, choices=[{"index": 0, "delta": {"content": "Str"}}]),
                    FakeModelResponse(model=model, choices=[{"index": 0, "delta": {"content": "eam"}, "finish_reason": "stop"}],
                                      usage={"prompt_tokens": 6, "completion_tokens": 2, "prompt_tokens_details": {"cached_tokens": 4}}),
                ]
            )
        return FakeModelResponse(
            id="r1",
            model="claude-3-5-haiku",
            choices=[{"index": 0, "message": {"role": "assistant", "content": "Done", "reasoning_content": "why"}, "finish_reason": "stop"}],
            usage={"prompt_tokens": 100, "completion_tokens": 10, "prompt_tokens_details": {"cached_tokens": 60}, "cache_creation_input_tokens": 20},
            hidden={"response_cost": 0.00042, "api_base": "https://bedrock-runtime.eu-west-1.amazonaws.com", "custom_llm_provider": "bedrock", "_response_ms": 900.5, "x-litellm-attempted-retries": 1},
        )

    async def acompletion(model, messages=None, stream=False, **kwargs):
        return completion(model, messages, stream=False, **kwargs)

    def embedding(model, input=None, **kwargs):
        return FakeModelResponse(object="list", model=model, data=[{"embedding": [0.0] * 16}], usage={"prompt_tokens": 3, "total_tokens": 3})

    def text_completion(model, prompt=None, **kwargs):
        return FakeModelResponse(model=model, choices=[{"text": "tc", "finish_reason": "length"}], usage={"prompt_tokens": 2, "completion_tokens": 1})

    return types.SimpleNamespace(completion=completion, acompletion=acompletion, embedding=embedding, text_completion=text_completion)


def test_wrap_litellm_completion(ledger):
    litellm = wrap_litellm(fake_litellm_module())
    litellm.completion(model="bedrock/anthropic.claude-3-5-haiku-20241022-v1:0", messages=[{"role": "user", "content": "x"}], api_key="sk-secret")
    run = by_name(ledger, "litellm.completion")
    md = run.metadata
    assert md["provider"] == "amazon_bedrock" and md["litellm_provider"] == "bedrock"
    assert md["model"] == "anthropic.claude-3-5-haiku-20241022-v1:0"
    assert md["litellm_requested_model"] == "bedrock/anthropic.claude-3-5-haiku-20241022-v1:0"
    assert "response_cost" not in md
    assert md["server_host"] == "bedrock-runtime.eu-west-1.amazonaws.com"
    assert md["latency_ms"] == 900.5
    assert md["litellm_attempted_retries"] == 1
    assert "api_key" not in run.inputs and "sk-secret" not in str(run.inputs)
    assert run.outputs["usage"] == {
        "input_tokens": 100, "output_tokens": 10, "total_tokens": 110,
        "input_token_details": {"cache_read": 60, "cache_creation": 20},
    }
    assert run.outputs["message"]["content"][0] == {"type": "thinking", "thinking": "why"}


def test_wrap_litellm_stream_embedding_text_and_async(ledger):
    litellm = wrap_litellm(fake_litellm_module())
    list(litellm.completion(model="ollama_chat/llama3.2", messages=[], stream=True))
    litellm.embedding(model="hosted_vllm/bge-m3", input=["x"])
    litellm.text_completion(model="gpt-3.5-turbo-instruct", prompt="p")
    streamed = by_name(ledger, "litellm.completion")
    assert streamed.metadata["provider"] == "ollama" and streamed.metadata["model"] == "llama3.2"
    assert streamed.outputs["message"]["content"] == [{"type": "text", "text": "Stream"}]
    assert streamed.outputs["usage"]["input_token_details"] == {"cache_read": 4}
    emb = by_name(ledger, "litellm.embedding")
    assert emb.kind == "embedding" and emb.metadata["provider"] == "vllm"
    assert emb.outputs["embeddings"] == [{"dims": 16}]
    text = by_name(ledger, "litellm.text_completion")
    assert text.metadata["provider"] == "litellm" and text.outputs["message"]["content"] == [{"type": "text", "text": "tc"}]


async def test_wrap_litellm_async(ledger):
    litellm = wrap_litellm(fake_litellm_module())
    await litellm.acompletion(model="bedrock/x", messages=[])
    assert by_name(ledger, "litellm.completion").end_time is not None


def _callback_kwargs(call_id, **extra):
    return {
        "litellm_call_id": call_id,
        "model": "ollama/llama3.2",
        "messages": [{"role": "user", "content": "hi"}],
        "optional_params": {"temperature": 0.2},
        "litellm_params": {"api_base": "http://localhost:11434"},
        "call_type": "completion",
        "standard_logging_object": {"hidden_params": {}, "model_group": "local-llama"},
        **extra,
    }


def test_litellm_callback_success_nests_under_record(ledger):
    cb = LindemanTraceCallback(tags=["proxy"])
    response = FakeModelResponse(
        model="llama3.2", choices=[{"index": 0, "message": {"role": "assistant", "content": "Yo"}, "finish_reason": "stop"}],
        usage={"prompt_tokens": 5, "completion_tokens": 2},
    )
    start = dt.datetime.now()
    end = start + dt.timedelta(seconds=1)

    @record
    def app():
        kwargs = _callback_kwargs("call-1")
        kwargs["response_cost"] = 0.0001
        cb.log_pre_api_call("ollama/llama3.2", kwargs["messages"], kwargs)
        cb.log_success_event(kwargs, response, start, end)  # LiteLLM may run this on another thread
        return "ok"

    app()
    run, parent = by_name(ledger, "litellm.completion"), by_name(ledger, "app")
    assert run.parent_id == parent.id and run.trace_id == parent.trace_id
    md = run.metadata
    assert md["provider"] == "ollama" and md["model"] == "llama3.2"
    assert md["server_host"] == "localhost:11434" and md["litellm_model_group"] == "local-llama"
    assert md["method"] == "litellm_callback"
    assert "response_cost" not in md
    assert run.outputs["usage"]["input_tokens"] == 5
    assert run.inputs["temperature"] == 0.2
    assert "proxy" in run.tags
    assert run.end_time is not None and abs((run.end_time - run.start_time).total_seconds() - 1) < 0.01


async def test_litellm_callback_failure_and_stream_end(ledger):
    cb = LindemanTraceCallback(project="proxy-calls")
    now = dt.datetime.now()
    await cb.async_log_failure_event(_callback_kwargs("c2", exception=TimeoutError("upstream timed out")), None, now, now)
    complete = FakeModelResponse(model="m", choices=[{"index": 0, "message": {"role": "assistant", "content": "full"}, "finish_reason": "stop"}])
    await cb.async_log_stream_event(_callback_kwargs("c3"), complete, now, now)
    await cb.async_log_success_event(_callback_kwargs("c3", complete_streaming_response=complete), None, now, now)
    runs = all_runs(ledger, name="litellm.completion")
    assert len(runs) == 2 and {r.project for r in runs} == {"proxy-calls"}
    failed = [r for r in runs if r.error][0]
    assert "upstream timed out" in failed.error and failed.metadata["error_type"] == "TimeoutError"
    ok = [r for r in runs if not r.error][0]
    assert ok.outputs["message"]["content"] == [{"type": "text", "text": "full"}]


def test_litellm_callback_skips_calls_traced_by_wrapper(ledger):
    cb = LindemanTraceCallback()
    module = fake_litellm_module()
    inner = module.completion

    def completion_with_callbacks(model, messages=None, stream=False, **kwargs):
        kw = _callback_kwargs("c4", model=model)
        cb.log_pre_api_call(model, messages, kw)
        result = inner(model, messages, stream=stream, **kwargs)
        cb.log_success_event(kw, result, dt.datetime.now(), dt.datetime.now())
        return result

    module.completion = completion_with_callbacks
    wrap_litellm(module).completion(model="bedrock/x", messages=[])
    assert len(all_runs(ledger)) == 1


# ===================================================================== vLLM
@dataclass
class FakeCompletion:
    index: int
    text: str
    token_ids: list
    finish_reason: str = "stop"
    stop_reason: object = None
    cumulative_logprob: float = -1.5


@dataclass
class FakeMetrics:
    arrival_time: float
    first_scheduled_time: float
    first_token_time: float
    last_token_time: float
    finished_time: float
    time_in_queue: float = 0.01


@dataclass
class FakeRequestOutput:
    request_id: str
    prompt: str
    prompt_token_ids: list
    outputs: list
    metrics: FakeMetrics = None
    finished: bool = True


@dataclass
class FakeSamplingParams:
    temperature: float = 0.7
    top_p: float = 0.9
    max_tokens: int = 64
    n: int = 1
    stop: list = field(default_factory=lambda: ["</s>"])
    seed: int = 42
    top_k: int = -1


class FakeLLM:
    def __init__(self):
        self.llm_engine = types.SimpleNamespace(model_config=types.SimpleNamespace(model="meta-llama/Llama-3.1-8B-Instruct"))

    def _out(self, i, text, n=1):
        t0 = 1_700_000_000.0 + i
        return FakeRequestOutput(
            request_id=str(i),
            prompt=f"p{i}",
            prompt_token_ids=list(range(10 + i)),
            outputs=[FakeCompletion(j, text + str(j) if n > 1 else text, list(range(20))) for j in range(n)],
            metrics=FakeMetrics(t0, t0 + 0.01, t0 + 0.1, t0 + 1.1, t0 + 1.1),
        )

    def generate(self, prompts=None, sampling_params=None, use_tqdm=True, lora_request=None):
        if isinstance(prompts, str):
            prompts = [prompts]
        n = getattr(sampling_params, "n", 1) if sampling_params is not None and not isinstance(sampling_params, list) else 1
        return [self._out(i, "out", n) for i, _ in enumerate(prompts)]

    def chat(self, messages, sampling_params=None, use_tqdm=True):
        batch = messages if messages and isinstance(messages[0], list) else [messages]
        return [self._out(i, "chat") for i, _ in enumerate(batch)]


def test_vllm_single_prompt(ledger):
    llm = wrap_vllm(FakeLLM())
    llm.generate("Hello", FakeSamplingParams())
    run = by_name(ledger, "vllm.generate")
    md = run.metadata
    assert run.kind == "llm" and run.parent_id is None
    assert md["provider"] == "vllm" and md["model"] == "meta-llama/Llama-3.1-8B-Instruct"
    assert md["sampling_params"] == {"temperature": 0.7, "top_p": 0.9, "top_k": -1, "max_tokens": 64, "n": 1, "stop": ["</s>"], "seed": 42}
    assert md["temperature"] == 0.7 and md["max_tokens"] == 64 and md["stop"] == ["</s>"]
    assert md["time_to_first_token_ms"] == pytest.approx(100, abs=0.01)
    assert md["tokens_per_second"] == pytest.approx(20.0)
    assert md["finish_reason"] == "stop"
    assert run.outputs["usage"] == {"input_tokens": 10, "output_tokens": 20, "total_tokens": 30}
    assert run.inputs["messages"] == [{"role": "user", "content": "Hello"}]


def test_vllm_batch_layout_and_n(ledger):
    llm = wrap_vllm(FakeLLM())
    llm.generate(["a", "b", "c"], FakeSamplingParams(n=2))
    batch = by_name(ledger, "vllm.batch")
    children = all_runs(ledger, name="vllm.generate")
    assert batch.kind == "chain" and len(children) == 3
    assert all(c.parent_id == batch.id for c in children)
    assert batch.outputs["token_totals"] == {"input_tokens": 10 + 11 + 12, "output_tokens": 3 * 40}
    first = [c for c in children if c.inputs["messages"][0]["content"] == "a"][0]
    assert first.outputs["usage"]["output_tokens"] == 40
    assert [x["text"] for x in first.outputs["completions"]] == ["out0", "out1"]
    # Children take their times from RequestOutput.metrics.
    assert first.start_time == dt.datetime.fromtimestamp(1_700_000_000.0, dt.timezone.utc)


def test_vllm_chat_batch(ledger):
    llm = wrap_vllm(FakeLLM())
    llm.chat([[{"role": "user", "content": "x"}], [{"role": "user", "content": "y"}]])
    assert len(all_runs(ledger, name="vllm.chat")) == 2
    llm.chat([{"role": "user", "content": "single"}])
    singles = [r for r in all_runs(ledger, name="vllm.chat") if r.parent_id is None]
    assert len(singles) == 1 and singles[0].metadata["model_type"] == "chat"


# ================================================================ Anthropic
class FakeMessages:
    def create(self, **kwargs):
        if kwargs.get("stream"):
            return iter(
                [
                    {"type": "message_start", "message": {"id": "m", "role": "assistant", "content": [], "model": kwargs["model"], "usage": {"input_tokens": 3, "output_tokens": 0, "cache_creation_input_tokens": 100}}},
                    {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
                    {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Str"}},
                    {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "eamed"}},
                    {"type": "content_block_stop", "index": 0},
                    {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 4}},
                    {"type": "message_stop"},
                ]
            )
        return FakeResponse(
            id="msg_1", type="message", role="assistant", model=kwargs["model"],
            content=[{"type": "text", "text": "Hi"}], stop_reason="end_turn",
            usage={"input_tokens": 5, "output_tokens": 2, "cache_read_input_tokens": 50},
        )


class AnthropicBedrock:
    aws_region = "us-east-1"

    def __init__(self):
        self.messages = FakeMessages()


def test_wrap_anthropic_and_bedrock_client(ledger):
    direct = wrap_anthropic(types.SimpleNamespace(messages=FakeMessages()))
    direct.messages.create(model="claude-sonnet-4-5", system="s", messages=[{"role": "user", "content": "hi"}], max_tokens=10)
    run = by_name(ledger, "anthropic.messages")
    assert run.metadata["provider"] == "anthropic"
    assert run.inputs["messages"][0] == {"role": "system", "content": "s"}
    usage = run.outputs["usage"]
    assert (usage["input_tokens"], usage["output_tokens"], usage["total_tokens"]) == (55, 2, 57)
    assert usage["input_token_details"]["cache_read"] == 50

    bedrock = wrap_anthropic(AnthropicBedrock())
    list(bedrock.messages.create(model="us.anthropic.claude-3-5-haiku-20241022-v1:0", messages=[], max_tokens=5, stream=True))
    brun = by_name(ledger, "anthropic_bedrock.messages")
    assert brun.metadata["provider"] == "amazon_bedrock"
    assert brun.metadata["model_base"] == "anthropic.claude-3-5-haiku-20241022-v1:0"
    assert brun.metadata["bedrock_region"] == "us-east-1"
    assert brun.outputs["message"]["content"] == [{"type": "text", "text": "Streamed"}]
    assert brun.outputs["usage"]["input_tokens"] == 103
    assert brun.outputs["usage"]["input_token_details"]["cache_creation"] == 100

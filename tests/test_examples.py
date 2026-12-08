# Copyright 2026 Chris Lindeman
# SPDX-License-Identifier: Apache-2.0
"""Run every script in examples/ against fake SDK modules, so the examples keep working.

No model, server or AWS account is contacted: boto3, ollama, openai, vllm,
litellm and langchain_openai are replaced in sys.modules for each test.
"""

import io
import json
import runpy
import sys
import types
from pathlib import Path

import pytest

import lindeman_trace
from tests.helpers import all_runs
from tests.test_wrap_bedrock import FakeBedrock
from tests.test_wrap_local import FakeLLM, FakeOllama, FakeSamplingParams

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


class AttrDict(dict):
    """A dict that also allows attribute access, like the SDKs' response objects."""

    def __getattr__(self, name):
        try:
            return wrap(self[name])
        except KeyError:
            raise AttributeError(name) from None

    def model_dump(self, **_):
        return json.loads(json.dumps(self))


def wrap(value):
    if isinstance(value, dict) and not isinstance(value, AttrDict):
        return AttrDict(value)
    if isinstance(value, list):
        return [wrap(v) for v in value]
    return value


def chat_response(text="Fake answer.", model="fake-model"):
    return AttrDict(
        id="r1",
        model=model,
        choices=[{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
        usage={"prompt_tokens": 12, "completion_tokens": 4, "total_tokens": 16},
    )


def chat_chunks():
    return iter(
        [
            AttrDict(id="c", model="m", choices=[{"index": 0, "delta": {"content": "Fa"}}]),
            AttrDict(id="c", model="m", choices=[{"index": 0, "delta": {"content": "ke"}, "finish_reason": "stop"}]),
            AttrDict(id="c", model="m", choices=[], usage={"prompt_tokens": 5, "completion_tokens": 2}),
        ]
    )


def run_example(name, monkeypatch, argv=()):
    monkeypatch.setattr(sys, "argv", [name, *argv])
    runpy.run_path(str(EXAMPLES / name), run_name="__main__")
    lindeman_trace.default_ledger().flush()


def install(monkeypatch, name, module):
    monkeypatch.setitem(sys.modules, name, module)


def test_demo_no_model(monkeypatch, tmp_path):
    monkeypatch.setattr("time.sleep", lambda _s: None)
    namespace = runpy.run_path(str(EXAMPLES / "00_demo_no_model.py"))
    monkeypatch.setitem(namespace["main"].__globals__, "DB", tmp_path / "demo.db")
    namespace["main"]()
    ledger = lindeman_trace.Ledger(db_path=tmp_path / "demo.db")
    runs = all_runs(ledger)
    assert {r.name for r in runs} >= {"answer", "retrieve", "draft", "ollama.chat", "bedrock.converse", "word_count"}
    assert sum(1 for r in runs if r.name == "answer" and r.error) == 1


def test_bedrock_example(monkeypatch, ledger):
    converse = {
        "output": {"message": {"role": "assistant", "content": [{"text": "A ledger records transactions."}]}},
        "stopReason": "end_turn",
        "usage": {"inputTokens": 10, "outputTokens": 6, "totalTokens": 16},
        "metrics": {"latencyMs": 300},
    }
    stream = [
        {"messageStart": {"role": "assistant"}},
        {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": "Oak, ash, elm."}}},
        {"contentBlockStop": {"contentBlockIndex": 0}},
        {"messageStop": {"stopReason": "end_turn"}},
        {"metadata": {"usage": {"inputTokens": 8, "outputTokens": 5, "totalTokens": 13}, "metrics": {"latencyMs": 200}}},
    ]
    nova = {
        "output": {"message": {"role": "assistant", "content": [{"text": "4"}]}},
        "stopReason": "end_turn",
        "usage": {"inputTokens": 7, "outputTokens": 1, "totalTokens": 8},
    }
    fake = FakeBedrock(converse=converse, stream_events=stream, invoke_body=nova)
    install(monkeypatch, "boto3", types.SimpleNamespace(client=lambda *a, **k: fake))
    run_example("01_bedrock.py", monkeypatch)
    names = [r.name for r in all_runs(ledger)]
    for expected in ("ask", "ask_streaming", "ask_invoke_model", "bedrock.converse", "bedrock.converse_stream", "bedrock.invoke_model"):
        assert expected in names


def test_ollama_example(monkeypatch, ledger):
    install(monkeypatch, "ollama", types.SimpleNamespace(Client=FakeOllama))
    run_example("02_ollama.py", monkeypatch)
    names = [r.name for r in all_runs(ledger)]
    assert names.count("ollama.chat") == 2 and "ollama.embed" in names


def fake_openai_module():
    class OpenAI:
        def __init__(self, base_url=None, api_key=None):
            self.base_url = base_url

            def create(**kwargs):
                return chat_chunks() if kwargs.get("stream") else chat_response()

            self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=create))

    return types.SimpleNamespace(OpenAI=OpenAI)


def test_vllm_server_example(monkeypatch, ledger):
    install(monkeypatch, "openai", fake_openai_module())
    run_example("03_vllm.py", monkeypatch, ["server"])
    llm_runs = [r for r in all_runs(ledger) if r.kind == "llm"]
    assert len(llm_runs) == 2 and all(r.metadata["provider"] == "vllm" for r in llm_runs)


def test_vllm_offline_example(monkeypatch, ledger):
    install(monkeypatch, "vllm", types.SimpleNamespace(LLM=lambda model=None: FakeLLM(), SamplingParams=FakeSamplingParams))
    run_example("03_vllm.py", monkeypatch, ["offline"])
    names = [r.name for r in all_runs(ledger)]
    assert "vllm.batch" in names and names.count("vllm.generate") == 3


def test_litellm_example(monkeypatch, ledger):
    class CustomLogger:
        def __init__(self, *args, **kwargs):
            pass

    custom_logger = types.ModuleType("litellm.integrations.custom_logger")
    custom_logger.CustomLogger = CustomLogger
    litellm = types.ModuleType("litellm")
    litellm.callbacks = []

    def completion(model, messages=None, **kwargs):
        response = chat_response(model=model)
        # LiteLLM calls its registered callbacks after each call.
        for cb in list(litellm.callbacks):
            call = {"model": model, "messages": messages, "litellm_call_id": "x", "litellm_params": {}, "optional_params": {}}
            cb.log_pre_api_call(model, messages, call)
            import datetime as dt

            now = dt.datetime.now()
            cb.log_success_event(call, response, now, now)
        return response

    litellm.completion = completion
    install(monkeypatch, "litellm", litellm)
    install(monkeypatch, "litellm.integrations", types.ModuleType("litellm.integrations"))
    install(monkeypatch, "litellm.integrations.custom_logger", custom_logger)
    monkeypatch.delitem(sys.modules, "lindeman_trace.integrations.litellm", raising=False)
    run_example("04_litellm.py", monkeypatch)
    llm_runs = [r for r in all_runs(ledger) if r.kind == "llm"]
    assert len(llm_runs) == 2 and all(r.metadata["provider"] == "ollama" for r in llm_runs)


def test_langchain_example(monkeypatch, ledger):
    from langchain_core.language_models.fake_chat_models import FakeListChatModel

    class ChatOpenAI(FakeListChatModel):
        def __init__(self, base_url=None, api_key=None, model=None):
            super().__init__(responses=["Fake answer one.", "Fake answer two."])

    install(monkeypatch, "langchain_openai", types.SimpleNamespace(ChatOpenAI=ChatOpenAI))
    run_example("05_langchain.py", monkeypatch)
    runs = all_runs(ledger)
    answer = next(r for r in runs if r.name == "answer")
    assert any(r.parent_id == answer.id for r in runs)
    assert sum(1 for r in runs if r.kind == "llm") == 2


def test_assess_example(monkeypatch, tmp_path):
    source = (EXAMPLES / "06_assess.py").read_text().replace(
        'Path(__file__).with_name("assess.db")', repr(str(tmp_path / "assess.db"))
    )
    script = tmp_path / "06_assess.py"
    script.write_text(source)
    out = io.StringIO()
    monkeypatch.setattr(sys, "stdout", out)
    runpy.run_path(str(script), run_name="__main__")
    text = out.getvalue()
    assert "Capital of Japan" in text and "'exact_match': False" in text

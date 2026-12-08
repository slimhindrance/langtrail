# Copyright 2026 Chris Lindeman
# SPDX-License-Identifier: Apache-2.0

"""LindemanTracer with langchain-core fakes. No model or tracing server is contacted."""

import warnings

import pytest

pytest.importorskip("langchain_core")

from langchain_core.language_models.fake_chat_models import FakeListChatModel, GenericFakeChatModel  # noqa: E402
from langchain_core.messages import AIMessage  # noqa: E402
from langchain_core.output_parsers import StrOutputParser  # noqa: E402
from langchain_core.prompts import ChatPromptTemplate  # noqa: E402
from langchain_core.runnables import RunnableLambda  # noqa: E402
from langchain_core.tools import tool  # noqa: E402

from lindeman_trace import record  # noqa: E402
from lindeman_trace.integrations.langchain import LindemanTracer, tracing  # noqa: E402
from tests.helpers import all_runs, by_name  # noqa: E402


def make_chain(responses=("Paris",)):
    prompt = ChatPromptTemplate.from_messages([("system", "Answer briefly."), ("human", "{question}")])
    model = FakeListChatModel(responses=list(responses))
    return prompt | model | StrOutputParser()


def test_prompt_model_parser_chain(ledger):
    tracer = LindemanTracer(project="lc")
    assert make_chain().invoke({"question": "Capital of France?"}, config={"callbacks": [tracer], "tags": ["t1"]}) == "Paris"
    runs = all_runs(ledger)
    by_type = {r.kind: r for r in runs}
    assert {"chain", "prompt", "llm", "parser"} <= set(by_type)
    root = [r for r in runs if r.parent_id is None][0]
    assert root.name == "RunnableSequence" and root.project == "lc"
    assert all(r.trace_id == root.id for r in runs)
    assert all(r.order_key.startswith(root.order_key) for r in runs)
    assert all(r.end_time is not None for r in runs)
    llm = by_type["llm"]
    assert llm.parent_id == root.id
    assert llm.inputs["messages"][0] == {"role": "system", "content": "Answer briefly."}
    assert llm.inputs["messages"][1] == {"role": "user", "content": "Capital of France?"}
    assert llm.outputs["message"]["content"] == [{"type": "text", "text": "Paris"}]
    assert llm.metadata["method"] == "langchain"
    assert "t1" in root.tags
    assert root.outputs == {"output": "Paris"}
    assert root.inputs == {"question": "Capital of France?"}


def test_usage_and_provider_metadata(ledger):
    class UsageModel(GenericFakeChatModel):
        def _get_ls_params(self, stop=None, **kwargs):
            # LangChain's own metadata keys; the tracer maps them to lindeman-trace's names.
            return {"ls_provider": "amazon_bedrock", "ls_model_name": "anthropic.claude-3-haiku", "ls_model_type": "chat"}

    message = AIMessage(
        content="hi",
        usage_metadata={
            "input_tokens": 120,
            "output_tokens": 7,
            "total_tokens": 127,
            "input_token_details": {"cache_read": 100, "cache_creation": 0},
        },
        response_metadata={"stopReason": "end_turn", "model_id": "anthropic.claude-3-haiku"},
    )
    model = UsageModel(messages=iter([message]))
    model.invoke("x", config={"callbacks": [LindemanTracer()]})
    run = all_runs(ledger)[0]
    assert run.metadata["provider"] == "amazon_bedrock"
    assert run.metadata["model"] == "anthropic.claude-3-haiku" and run.metadata["model_type"] == "chat"
    assert not any(k.startswith("ls_") for k in run.metadata)
    assert run.outputs["usage"]["input_token_details"] == {"cache_read": 100, "cache_creation": 0}
    assert run.outputs["message"]["stop_reason"] == "end_turn"
    row = ledger.store.run_row(str(run.id))
    assert (row["provider"], row["input_tokens"], row["cache_read_tokens"], row["output_tokens"]) == ("amazon_bedrock", 120, 100, 7)


def test_llm_output_token_usage_fallback(ledger):
    from langchain_core.language_models.fake import FakeListLLM
    from langchain_core.outputs import Generation, LLMResult

    class LLMWithUsage(FakeListLLM):
        def _generate(self, prompts, stop=None, run_manager=None, **kwargs):
            return LLMResult(
                generations=[[Generation(text="ok")]],
                llm_output={"token_usage": {"prompt_tokens": 11, "completion_tokens": 3, "prompt_tokens_details": {"cached_tokens": 5}}},
            )

    LLMWithUsage(responses=["ok"]).invoke("p", config={"callbacks": [LindemanTracer()]})
    run = all_runs(ledger)[0]
    assert run.outputs["usage"]["input_tokens"] == 11
    assert run.outputs["usage"]["input_token_details"] == {"cache_read": 5}


def test_langchain_inside_record(ledger):
    chain = make_chain()

    @record
    def answer(question):
        with tracing():
            return chain.invoke({"question": question})

    answer("q")
    parent = by_name(ledger, "answer")
    lc_root = by_name(ledger, "RunnableSequence")
    assert lc_root.parent_id == parent.id
    assert lc_root.trace_id == parent.trace_id
    assert lc_root.order_key.startswith(parent.order_key + ".")
    assert all(r.trace_id == parent.trace_id for r in all_runs(ledger))


def test_record_inside_langchain(ledger):
    @record(kind="tool")
    def lookup(x):
        return f"looked up {x}"

    @record
    def outer_helper(x):
        return lookup(x)

    chain = RunnableLambda(lambda d: outer_helper(d["q"])) | RunnableLambda(lambda s: s.upper())
    with tracing(project="mixed"):
        assert chain.invoke({"q": "k"}) == "LOOKED UP K"
    helper = by_name(ledger, "outer_helper")
    lam = [r for r in all_runs(ledger) if r.name == "RunnableLambda" and r.id == helper.parent_id]
    assert lam, "record function should nest under the LangChain lambda run"
    root = by_name(ledger, "RunnableSequence")
    assert helper.trace_id == root.id
    assert by_name(ledger, "lookup").parent_id == helper.id
    assert helper.project == "mixed"


async def test_async_nesting_both_ways(ledger):
    @record
    async def inner(x):
        return x * 2

    async def step(x):
        return await inner(x)

    chain = RunnableLambda(step)

    @record
    async def outer():
        with tracing():
            return await chain.ainvoke(3)

    assert await outer() == 6
    o, lam, i = by_name(ledger, "outer"), by_name(ledger, "step"), by_name(ledger, "inner")
    assert lam.parent_id == o.id and i.parent_id == lam.id
    assert len({o.trace_id, lam.trace_id, i.trace_id}) == 1


def test_tool_and_error_capture(ledger):
    @tool
    def divide(a: int, b: int) -> float:
        """Divide a by b."""
        return a / b

    def fail(_):
        raise ValueError("chain step failed")

    with tracing():
        assert divide.invoke({"a": 6, "b": 3}) == 2
        with pytest.raises(ZeroDivisionError):
            divide.invoke({"a": 1, "b": 0})
        with pytest.raises(ValueError):
            (RunnableLambda(lambda x: x) | RunnableLambda(fail)).invoke(1)
    tools = all_runs(ledger, name="divide")
    assert {r.kind for r in tools} == {"tool"}
    assert any("ZeroDivisionError" in (r.error or "") for r in tools)
    failed = by_name(ledger, "fail")
    assert "chain step failed" in failed.error
    assert "chain step failed" in by_name(ledger, "RunnableSequence").error


def test_streaming_records_tokens(ledger):
    model = GenericFakeChatModel(messages=iter([AIMessage(content="one two")]))
    with tracing():
        text = "".join(chunk.content for chunk in model.stream("x"))
    assert text == "one two"
    run = all_runs(ledger)[0]
    assert any(e.get("name") == "new_token" for e in run.events)


def test_ledger_context_manager_scoped(ledger):
    chain = make_chain(["a", "b"])
    with tracing():
        chain.invoke({"question": "1"})
    chain.invoke({"question": "2"})  # outside: not recorded
    assert len(all_runs(ledger, name="RunnableSequence")) == 1


def test_tracing_disabled_context_skips(ledger):
    from lindeman_trace import ledger_context

    with ledger_context(enabled=False), tracing():
        make_chain().invoke({"question": "x"})
    assert all_runs(ledger) == []


def test_remote_tracing_env_warning(monkeypatch):
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "true")
    with pytest.warns(RuntimeWarning, match="off this machine"):
        LindemanTracer()
    monkeypatch.delenv("LANGCHAIN_TRACING_V2")
    monkeypatch.setenv("LANGSMITH_TRACING", "TRUE")
    with pytest.warns(RuntimeWarning, match="LANGSMITH_TRACING"):
        LindemanTracer()
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        LindemanTracer()

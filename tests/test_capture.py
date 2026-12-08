# Copyright 2026 Chris Lindeman
# SPDX-License-Identifier: Apache-2.0

import asyncio
import datetime as dt
import re
import uuid

import pytest

import lindeman_trace as rl
from lindeman_trace import Ledger, RunNode, ledger_context, record, step
from lindeman_trace.capture import ContextPool, current_run
from lindeman_trace.run_node import order_key_segment, parse_order_key
from tests.helpers import all_runs, by_name

SEGMENT = re.compile(r"^\d{8}T\d{6}\d{6}Z[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")


# ------------------------------------------------------------- order key
def test_order_key_segment_format():
    rid = uuid.UUID("1b64098b-4ab7-43f6-afee-992304f198d8")
    when = dt.datetime(2023, 9, 14, 22, 31, 55, 647000, tzinfo=dt.timezone.utc)
    assert order_key_segment(when, rid) == "20230914T223155647000Z1b64098b-4ab7-43f6-afee-992304f198d8"


def test_order_key_converts_to_utc():
    rid = uuid.uuid4()
    local = dt.datetime(2024, 1, 1, 12, 0, 0, 5, tzinfo=dt.timezone(dt.timedelta(hours=2)))
    assert order_key_segment(local, rid).startswith("20240101T100000000005Z")


def test_root_and_child_order_key():
    root = RunNode(name="root")
    child = root.child("child")
    grandchild = child.child("gc")
    assert SEGMENT.match(root.order_key)
    assert root.trace_id == root.id
    assert child.order_key.startswith(root.order_key + ".")
    assert grandchild.order_key.split(".")[0] == root.order_key
    parsed = parse_order_key(grandchild.order_key)
    assert [p[1] for p in parsed] == [root.id, child.id, grandchild.id]
    assert grandchild.parent_id == child.id and grandchild.trace_id == root.id


# ------------------------------------------------------------------ nesting
def test_nested_record_records_tree(ledger):
    @record(kind="tool")
    def leaf(x):
        return x + 1

    @record
    def middle(x):
        return leaf(x) * 2

    @record
    def top(x):
        return middle(x)

    assert top(1) == 4
    runs = {r.name: r for r in all_runs(ledger)}
    assert set(runs) == {"top", "middle", "leaf"}
    assert runs["middle"].parent_id == runs["top"].id
    assert runs["leaf"].parent_id == runs["middle"].id
    assert {r.trace_id for r in runs.values()} == {runs["top"].id}
    assert runs["leaf"].kind == "tool"
    trace = ledger.get_trace(runs["top"].trace_id)
    assert [r.name for r in trace] == ["top", "middle", "leaf"]
    assert runs["top"].outputs == {"output": 4}
    assert runs["top"].metadata["method"] == "record"


def test_input_capture_defaults_kwargs_and_self(ledger):
    class Agent:
        @record
        def act(self, a, b=2, *args, c=3, **extra):
            return a

    Agent().act(1, 5, 6, d=4)
    run = by_name(ledger, "act")
    assert run.inputs == {"a": 1, "b": 5, "args": [6], "c": 3, "d": 4}


def test_outputs_normalized(ledger):
    @record
    def returns_none():
        return None

    @record
    def returns_dict():
        return {"a": 1}

    returns_none()
    returns_dict()
    assert by_name(ledger, "returns_none").outputs == {"output": None}
    assert by_name(ledger, "returns_dict").outputs == {"a": 1}


def test_error_recorded_with_traceback_and_reraised(ledger):
    @record
    def broken():
        raise ValueError("bad input")

    with pytest.raises(ValueError):
        broken()
    run = by_name(ledger, "broken")
    assert run.error.startswith("ValueError('bad input')\n\nTraceback")
    assert "in broken" in run.error
    assert "lindeman_trace/capture.py" not in run.error
    assert run.end_time is not None


def test_run_node_injection_and_set_outputs_win(ledger):
    @record
    def fn(x, run_node=None):
        run_node.set(outputs={"explicit": True})
        run_node.add_metadata({"seen": x})
        return {"auto": True}

    fn(3)
    run = by_name(ledger, "fn")
    assert run.outputs == {"explicit": True}
    assert run.inputs == {"x": 3}
    assert run.metadata["seen"] == 3


def test_lindeman_trace_extra_run_id_name_and_on_end(ledger):
    rid = uuid.uuid4()
    seen = []

    @record
    def fn():
        return 1

    fn(lindeman_trace_extra={"run_id": rid, "name": "renamed", "on_end": seen.append, "metadata": {"k": "v"}})
    run = ledger.read_run(rid)
    assert run.name == "renamed" and run.metadata["k"] == "v"
    assert seen and seen[0].id == rid


# ------------------------------------------------------------ async & gens
async def test_async_function_and_context(ledger):
    @record
    async def inner():
        await asyncio.sleep(0)
        return current_run().name

    @record
    async def outer():
        return await inner()

    assert await outer() == "inner"
    runs = {r.name: r for r in all_runs(ledger)}
    assert runs["inner"].parent_id == runs["outer"].id


async def test_async_error_and_cancellation(ledger):
    @record
    async def fails():
        raise RuntimeError("nope")

    @record
    async def slow():
        await asyncio.sleep(10)

    with pytest.raises(RuntimeError):
        await fails()
    task = asyncio.ensure_future(slow())
    await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert "RuntimeError" in by_name(ledger, "fails").error
    assert "CancelledError" in by_name(ledger, "slow").error


def test_generator_with_combine_stream_and_new_token_events(ledger):
    @record(kind="llm", combine_stream=lambda chunks: {"text": "".join(chunks)})
    def stream():
        yield "Hel"
        yield "lo"

    assert list(stream()) == ["Hel", "lo"]
    run = by_name(ledger, "stream")
    assert run.outputs == {"text": "Hello"}
    tokens = [e["kwargs"]["token"] for e in run.events if e["name"] == "new_token"]
    assert tokens == ["Hel", "lo"]


def test_generator_return_value_and_send(ledger):
    @record
    def echo():
        received = yield 1
        yield received
        return "end"

    gen = echo()
    assert next(gen) == 1
    assert gen.send("x") == "x"
    with pytest.raises(StopIteration):
        next(gen)
    assert by_name(ledger, "echo").outputs == {"output": [1, "x", "end"]}


def test_generator_error_keeps_partial_output(ledger):
    @record
    def partial():
        yield 1
        raise KeyError("k")

    with pytest.raises(KeyError):
        list(partial())
    run = by_name(ledger, "partial")
    assert run.outputs == {"output": [1]} and "KeyError" in run.error


def test_generator_closed_early_still_ends(ledger):
    @record
    def many():
        yield from range(100)

    gen = many()
    next(gen)
    gen.close()
    run = by_name(ledger, "many")
    assert run.end_time is not None and run.outputs == {"output": [0]}


async def test_async_generator(ledger):
    @record(combine_stream=sum)
    async def agen(n):
        for i in range(n):
            yield i

    assert [x async for x in agen(4)] == [0, 1, 2, 3]
    assert by_name(ledger, "agen").outputs == {"output": 6}


def test_stream_function_with_combine_stream(ledger):
    class Stream:
        def __init__(self):
            self.items = iter(["a", "b"])

        def __iter__(self):
            return self

        def __next__(self):
            return next(self.items)

        extra_attr = "kept"

    @record(kind="llm", combine_stream=lambda c: "".join(c), transform_outputs=lambda o: {"joined": o})
    def make():
        return Stream()

    s = make()
    assert s.extra_attr == "kept"
    assert list(s) == ["a", "b"]
    run = by_name(ledger, "make")
    assert run.outputs == {"joined": "ab"}  # transform_outputs also runs on stream paths


async def test_async_stream_error_is_recorded(ledger):
    class AStream:
        def __init__(self):
            self.n = 0

        def __aiter__(self):
            return self

        async def __anext__(self):
            self.n += 1
            if self.n == 2:
                raise ConnectionError("dropped")
            return "tok"

    @record(kind="llm", combine_stream=lambda c: "".join(c))
    async def make():
        return AStream()

    stream = await make()
    with pytest.raises(ConnectionError):
        async for _ in stream:
            pass
    run = by_name(ledger, "make")
    assert "ConnectionError" in run.error  # the async stream's error is recorded
    assert run.outputs == {"output": "tok"}


# ---------------------------------------------------------------- hooks
def test_failing_transform_inputs_keeps_raw_inputs(ledger):
    @record(transform_inputs=lambda d: 1 / 0)
    def fn(a):
        return a

    fn(1)
    run = by_name(ledger, "fn")
    assert run.inputs == {"a": 1}
    assert "ZeroDivisionError" in run.metadata["lindeman_trace_transform_inputs_error"]


def test_failing_transform_outputs_still_ends_run(ledger):
    @record(transform_outputs=lambda o: 1 / 0)
    def fn():
        return "raw"

    assert fn() == "raw"
    run = by_name(ledger, "fn")
    assert run.end_time is not None
    assert run.outputs == {"output": "raw"}
    assert "ZeroDivisionError" in run.metadata["lindeman_trace_transform_outputs_error"]


# --------------------------------------------------------- tags & metadata
def test_tag_and_metadata_inheritance(ledger):
    @record(tags=["child-tag"], metadata={"level": "child"})
    def child():
        return 1

    @record(tags=["parent-tag"], metadata={"level": "parent", "team": "x"})
    def parent():
        return child()

    with ledger_context(tags=["ctx"], metadata={"env": "test"}):
        parent()
    p, c = by_name(ledger, "parent"), by_name(ledger, "child")
    assert p.tags == ["ctx", "parent-tag"]
    assert c.tags == ["ctx", "parent-tag", "child-tag"]
    assert c.metadata["team"] == "x" and c.metadata["level"] == "child" and c.metadata["env"] == "test"


def test_project_resolution(ledger):
    @record(project="decorator-project")
    def child():
        return 1

    @record(project="root-project")
    def root():
        return child()

    root()
    assert by_name(ledger, "child").project == "root-project"
    with ledger_context(project="ctx-project"):
        child()
    names = {r.project for r in all_runs(ledger, name="child")}
    assert names == {"root-project", "ctx-project"}


def test_tracing_disabled_by_env_and_context(ledger, monkeypatch):
    @record
    def fn():
        return current_run()

    monkeypatch.setenv("LINDEMAN_TRACE_TRACING", "false")
    assert fn() is None
    with ledger_context(enabled=True):
        fn()
    monkeypatch.delenv("LINDEMAN_TRACE_TRACING")
    with ledger_context(enabled=False):
        fn()
    with ledger_context(enabled="local"):
        assert fn() is not None  # built in memory, not stored
    assert len(all_runs(ledger)) == 1


def test_trace_context_manager(ledger):
    with step("block", inputs={"q": 1}, tags=["t"]) as run:
        run.end(outputs={"a": 2})
    with pytest.raises(KeyError):
        with step("handled", exceptions_to_handle=(KeyError,)):
            raise KeyError("x")
    with pytest.raises(ValueError):
        with step("failing"):
            raise ValueError("boom")
    block = by_name(ledger, "block")
    assert block.outputs == {"a": 2} and block.metadata["method"] == "step"
    assert by_name(ledger, "handled").error is None
    assert by_name(ledger, "failing").error.startswith("ValueError: boom")


async def test_async_trace_nesting(ledger):
    @record
    async def inner():
        return 1

    async with step("outer") as run:
        await inner()
        run.end(outputs={"ok": True})
    assert by_name(ledger, "inner").parent_id == by_name(ledger, "outer").id


def test_thread_pool_propagates_context(ledger):
    @record
    def work(i):
        return i

    @record
    def fan_out():
        with ContextPool(max_workers=2) as pool:
            return list(pool.map(work, range(3)))

    fan_out()
    parent = by_name(ledger, "fan_out")
    assert all(r.parent_id == parent.id for r in all_runs(ledger, name="work"))


# ------------------------------------------------------------------ headers
def test_headers_round_trip(ledger):
    @record
    def remote_side():
        return current_run().parent_id

    with step("caller", tags=["a,b", "c"], metadata={"user": "x/y"}, project="proj") as caller:
        headers = caller.to_headers()
    assert headers["lindeman-trace"] == caller.order_key
    assert "lindeman-trace-tags=a%2Cb%2Cc" in headers["baggage"]
    parent = RunNode.from_headers({k.encode(): v.encode() for k, v in headers.items()})
    assert parent.id == caller.id and parent.trace_id == caller.trace_id
    assert parent.metadata["user"] == "x/y" and parent.project == "proj"
    assert parent.tags == sorted(["a", "b", "c"])
    with ledger_context(parent=headers):
        assert remote_side() == caller.id
    remote = by_name(ledger, "remote_side")
    assert remote.trace_id == caller.trace_id
    assert remote.order_key.startswith(caller.order_key + ".")
    assert RunNode.from_headers({}) is None


def test_usage_validation():
    run = RunNode(name="x")
    run.set(usage={"input_tokens": 1, "output_tokens": 2, "total_tokens": 3})
    with pytest.raises(ValueError):
        run.set(usage={"prompt_tokens": 1})


def test_sampling_is_per_trace(tmp_path):
    c = Ledger(db_path=tmp_path / "s.db", sampling_rate=0.0)

    @record(ledger=c)
    def child():
        return 1

    @record(ledger=c)
    def root():
        return child()

    root()
    c.flush()
    assert list(c.list_runs()) == []
    keep = Ledger(db_path=tmp_path / "k.db", sampling_rate=1.0)

    @record
    def child2():
        return 1

    @record
    def root2():
        return child2()

    with ledger_context(ledger=keep):
        root2()
    keep.flush()
    assert len(list(keep.list_runs())) == 2


def test_sampling_rate_env_validation(monkeypatch, tmp_path):
    monkeypatch.setenv("LINDEMAN_TRACE_SAMPLING_RATE", "2")
    with pytest.raises(ValueError):
        Ledger(db_path=tmp_path / "x.db")


def test_public_api_names():
    for name in ("record", "step", "ledger_context", "current_run", "RunNode", "Ledger"):
        assert hasattr(rl, name)
    assert hasattr(rl.wrappers, "wrap_bedrock") and hasattr(rl.wrappers, "wrap_anthropic")
    assert hasattr(rl.assessment, "assess") and rl.Score is rl.assessment.Score

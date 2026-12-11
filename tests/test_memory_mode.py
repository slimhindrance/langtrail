# Copyright 2026 Chris Lindeman
# SPDX-License-Identifier: Apache-2.0

"""Bounded memory mode: finished child runs are released once written; the store keeps the full tree."""

import asyncio
import datetime as dt
import gc
import logging
import tracemalloc
import weakref

import pytest

from langtrail import Ledger, RunNode, ledger_context, record, step
from langtrail.capture import ContextPool, current_run
from langtrail.viewer import render

PAYLOAD = 10_000


# ------------------------------------------------------------------ workload
@record("llm", name="model.call")
def model_call(prompt: str, n: int) -> dict:
    return {
        "content": prompt.upper(),
        "usage": {"input_tokens": 10 + n, "output_tokens": 3 + n, "total_tokens": 13 + 2 * n},
    }


@record
def stream_tokens(count: int):
    for i in range(count):
        yield f"tok{i}"


@record("tool")
def failing_tool(i: int) -> None:
    raise ValueError(f"tool {i} failed")


@record
def broken_stream():
    yield "first"
    raise RuntimeError("stream broke")


def expected_tokens(steps: int) -> dict:
    return {
        "input_tokens": sum(10 + i for i in range(steps)),
        "output_tokens": sum(3 + i for i in range(steps)),
        "total_tokens": sum(13 + 2 * i for i in range(steps)),
    }


def run_pipeline(steps: int, refs: list) -> RunNode:
    """A root with nested steps, model calls, a stream and failing children. Returns the root."""
    holder: list = []

    @record
    def pipeline(n: int) -> dict:
        holder.append(current_run())
        for i in range(n):
            with step(f"step-{i}") as s:
                refs.append(weakref.ref(s))
                model_call("hi", i)
                assert list(stream_tokens(2)) == ["tok0", "tok1"]
                try:
                    failing_tool(i)
                except ValueError:
                    pass
        try:
            list(broken_stream())
        except RuntimeError:
            pass
        try:
            with step("failing-step"):
                raise KeyError("missing")
        except KeyError:
            pass
        return {"steps": n}

    pipeline(steps)
    return holder[0]


# ------------------------------------------------------------- stored tree
def stored_rows(ledger: Ledger, trace_id) -> list[dict]:
    ledger.flush()
    return ledger.store.trace_runs(str(trace_id))


def assert_tree_integrity(rows: list[dict], root_id) -> None:
    """Every row belongs to the trace, points at a stored parent, and extends that parent's order key."""
    by_id = {r["id"]: r for r in rows}
    roots = [r for r in rows if r["parent_id"] is None]
    assert [r["id"] for r in roots] == [str(root_id)]
    for r in rows:
        assert r["trace_id"] == str(root_id)
        assert r["end_time"] is not None, f"{r['name']} was never finished"
        if r["parent_id"] is not None:
            parent = by_id[r["parent_id"]]
            assert r["order_key"].startswith(parent["order_key"] + ".")


def shape(rows: list[dict]) -> tuple:
    """The tree as nested ``(name, has_error, children)`` tuples, children in execution order."""
    children: dict = {}
    for r in rows:
        children.setdefault(r["parent_id"], []).append(r)

    def build(r: dict) -> tuple:
        kids = sorted(children.get(r["id"], []), key=lambda c: c["order_key"])
        return (r["name"], r["error"] is not None, tuple(build(k) for k in kids))

    (root,) = children[None]
    return build(root)


def run_shape(run) -> tuple:
    kids = sorted(run.children, key=lambda c: c.order_key)
    return (run.name, run.error is not None, tuple(run_shape(k) for k in kids))


# ------------------------------------------------------------ mode switches
def test_default_mode_keeps_the_tree(ledger):
    refs: list = []
    root = run_pipeline(3, refs)
    assert root.retain_children is True
    assert [c.name for c in root.children][:3] == ["step-0", "step-1", "step-2"]
    gc.collect()
    assert all(r() is not None for r in refs)
    assert [c.name for c in root.children[0].children] == ["model.call", "stream_tokens", "failing_tool"]


def test_bounded_mode_releases_finished_children(ledger):
    refs: list = []
    with ledger_context(memory_mode="bounded"):
        root = run_pipeline(3, refs)
    assert root.retain_children is False
    assert root.children == []
    gc.collect()
    assert refs and all(r() is None for r in refs)


def test_env_variable_selects_bounded_mode(ledger, monkeypatch):
    monkeypatch.setenv("LANGTRAIL_MEMORY_MODE", "bounded")
    root = run_pipeline(2, [])
    assert root.children == []


def test_tree_mode_stays_available_when_env_says_bounded(ledger, monkeypatch):
    monkeypatch.setenv("LANGTRAIL_MEMORY_MODE", "bounded")
    with ledger_context(memory_mode="tree"):
        root = run_pipeline(2, [])
    assert len(root.children) == 4  # step-0, step-1, broken_stream, failing-step


def test_unknown_env_value_warns_and_keeps_the_tree(ledger, monkeypatch):
    monkeypatch.setenv("LANGTRAIL_MEMORY_MODE", "tiny")
    with pytest.warns(RuntimeWarning, match="LANGTRAIL_MEMORY_MODE"):
        root = run_pipeline(1, [])
    assert root.children


def test_unknown_context_value_is_rejected():
    with pytest.raises(ValueError, match="memory_mode"):
        with ledger_context(memory_mode="small"):
            pass


def test_mode_is_fixed_by_the_root(ledger):
    """A child inherits its trace's mode even inside a block that asks for another."""
    holder: list = []

    @record
    def root_fn() -> None:
        holder.append(current_run())
        with ledger_context(memory_mode="tree"):
            model_call("x", 0)

    with ledger_context(memory_mode="bounded"):
        root_fn()
    assert holder[0].children == []


def test_local_mode_never_releases_unwritten_runs(ledger):
    """With enabled="local" nothing is written, so the in-memory tree is the only record and is kept."""
    with ledger_context(enabled="local", memory_mode="bounded"):
        with step("root") as root:
            model_call("x", 0)
            with step("inner"):
                pass
    assert [c.name for c in root.children] == ["model.call", "inner"]
    assert stored_rows(ledger, root.trace_id) == []


def test_child_written_finished_at_create_is_released(ledger):
    """The vLLM and LiteLLM integrations write finished children with one create record."""
    with ledger_context(memory_mode="bounded"):
        root = RunNode(name="batch", ledger=ledger)
    root.start_record()
    done = root.child("vllm.generate", kind="llm", end_time=dt.datetime.now(dt.timezone.utc), outputs={"text": "ok"})
    still_open = root.child("open")
    done.start_record()
    still_open.start_record()
    assert root.children == [still_open]
    assert done.parent is None and done.parent_id == root.id and done.trace_id == root.id
    still_open.finish_record()
    root.finish_record()
    assert root.children == []
    rows = stored_rows(ledger, root.id)
    assert_tree_integrity(rows, root.id)
    assert sorted(r["name"] for r in rows) == ["batch", "open", "vllm.generate"]


# ---------------------------------------------- the store keeps the full tree
def test_viewer_rebuilds_the_same_tree_in_both_modes(ledger):
    tree_root = run_pipeline(3, [])
    with ledger_context(memory_mode="bounded"):
        bounded_root = run_pipeline(3, [])
    tree_rows = stored_rows(ledger, tree_root.trace_id)
    bounded_rows = stored_rows(ledger, bounded_root.trace_id)
    assert_tree_integrity(bounded_rows, bounded_root.id)
    assert shape(bounded_rows) == shape(tree_rows)
    # The in-memory tree of tree mode matches what the store rebuilds for bounded mode.
    assert run_shape(tree_root) == shape(bounded_rows)
    rebuilt = ledger.read_run(bounded_root.id, load_children=True)
    assert run_shape(rebuilt) == shape(tree_rows)
    page = render.page_trace(ledger.store, str(bounded_root.trace_id))
    assert page is not None
    for name in {r["name"] for r in bounded_rows}:
        assert name in page


# ------------------------------------------------------------------- errors
def test_errors_are_recorded_and_failed_runs_released(ledger):
    refs: list = []
    with ledger_context(memory_mode="bounded"):
        root = run_pipeline(2, refs)
    gc.collect()
    assert all(r() is None for r in refs)
    rows = {r["name"]: r for r in stored_rows(ledger, root.trace_id)}
    assert "tool 1 failed" in rows["failing_tool"]["error"]
    assert "stream broke" in rows["broken_stream"]["error"]
    assert "KeyError" in rows["failing-step"]["error"]
    assert rows["pipeline"]["error"] is None


def test_failed_write_still_releases_the_run(ledger, monkeypatch, caplog):
    real_update = ledger.update_run

    def flaky_update(run_id, **kwargs):
        if kwargs.get("name") == "model.call":
            raise OSError("disk full")
        return real_update(run_id, **kwargs)

    monkeypatch.setattr(ledger, "update_run", flaky_update)
    refs: list = []

    @record
    def root_fn() -> None:
        for i in range(3):
            model_call("x", i)
        refs.append(current_run())

    with caplog.at_level(logging.WARNING, logger="langtrail.capture"):
        with ledger_context(memory_mode="bounded", ledger=ledger):
            root_fn()
    assert refs[0].children == []
    assert caplog.text.count("failed to record end of run 'model.call'") == 3
    rows = {r["name"] for r in stored_rows(ledger, refs[0].trace_id)}
    assert "root_fn" in rows


# ------------------------------------------------------------- token totals
def test_token_totals_match_tree_mode(ledger):
    steps = 4
    with ledger_context(project="tree-mode"):
        tree_root = run_pipeline(steps, [])
    with ledger_context(project="bounded-mode", memory_mode="bounded"):
        bounded_root = run_pipeline(steps, [])
    ledger.flush()
    summaries = {p["name"]: p for p in ledger.store.project_summaries()}
    expected = expected_tokens(steps)
    for project in ("tree-mode", "bounded-mode"):
        for key, value in expected.items():
            assert summaries[project][key] == value, (project, key)
    for project, root in (("tree-mode", tree_root), ("bounded-mode", bounded_root)):
        (trace,) = ledger.store.list_traces(summaries[project]["id"])
        assert trace["id"] == str(root.id)
        assert trace["trace_tokens"] == expected["total_tokens"]
        assert trace["run_count"] == summaries[project]["run_count"]


# ------------------------------------------------------------- async nesting
async def test_async_nesting_bounded(ledger):
    workers = 20
    refs: list = []
    holder: list = []
    in_flight: list = []

    @record("llm", name="amodel")
    async def amodel(i: int) -> dict:
        await asyncio.sleep(0)
        return {"usage": {"input_tokens": i, "output_tokens": 1, "total_tokens": i + 1}}

    @record
    async def agen(n: int):
        for j in range(n):
            await asyncio.sleep(0)
            yield j

    @record
    async def worker(i: int) -> int:
        refs.append(weakref.ref(current_run()))
        async with step(f"inner-{i}") as s:
            refs.append(weakref.ref(s))
            await amodel(i)
        in_flight.append(len(holder[0].children))
        chunks = [c async for c in agen(2)]
        if i % 5 == 0:
            raise RuntimeError(f"worker {i} failed")
        return len(chunks)

    @record
    async def root_fn() -> list:
        holder.append(current_run())
        results = await asyncio.gather(*(worker(i) for i in range(workers)), return_exceptions=True)
        return [r if isinstance(r, int) else repr(r) for r in results]

    with ledger_context(memory_mode="bounded"):
        await root_fn()

    root = holder[0]
    assert root.children == []
    assert 0 < max(in_flight) <= workers
    gc.collect()
    assert len(refs) == 2 * workers and all(r() is None for r in refs)

    rows = stored_rows(ledger, root.trace_id)
    assert_tree_integrity(rows, root.id)
    assert len(rows) == 1 + workers * 4  # worker, inner step, amodel, agen
    by_id = {r["id"]: r for r in rows}
    for r in rows:
        if r["name"] == "amodel":
            assert by_id[r["parent_id"]]["name"].startswith("inner-")
        elif r["name"] in ("agen",) or r["name"].startswith("inner-"):
            assert by_id[r["parent_id"]]["name"] == "worker"
        elif r["name"] == "worker":
            assert r["parent_id"] == str(root.id)
    assert sum(1 for r in rows if r["name"] == "worker" and r["error"]) == workers // 5
    assert sum(r["total_tokens"] or 0 for r in rows if r["kind"] == "llm") == sum(i + 1 for i in range(workers))


def test_thread_pool_children_are_released(ledger):
    holder: list = []

    @record
    def root_fn() -> None:
        holder.append(current_run())
        with ContextPool(max_workers=4) as pool:
            list(pool.map(lambda i: model_call("x", i), range(16)))

    with ledger_context(memory_mode="bounded"):
        root_fn()
    assert holder[0].children == []
    rows = stored_rows(ledger, holder[0].trace_id)
    assert_tree_integrity(rows, holder[0].id)
    assert sum(1 for r in rows if r["name"] == "model.call") == 16


# ------------------------------------------------------------ memory growth
def _retained_bytes(tmp_path, mode: str, children: int) -> int:
    """Memory still allocated after ``children`` child runs finish under a live root."""
    ledger = Ledger(db_path=tmp_path / f"{mode}-{children}.db", batch_size=10)
    result: dict = {}

    @record
    def child(payload: str) -> int:
        return len(payload)

    @record
    def root_fn() -> None:
        gc.collect()
        tracemalloc.start()
        try:
            base = tracemalloc.get_traced_memory()[0]
            for i in range(children):
                child("x" * PAYLOAD + str(i))
            ledger.flush()
            gc.collect()
            result["retained"] = tracemalloc.get_traced_memory()[0] - base
        finally:
            tracemalloc.stop()

    with ledger_context(memory_mode=mode, ledger=ledger):
        root_fn()
    ledger.cleanup()
    return result["retained"]


def test_memory_stays_flat_in_bounded_mode(tmp_path):
    children = 1000
    tree = _retained_bytes(tmp_path, "tree", children)
    bounded = _retained_bytes(tmp_path, "bounded", children)
    assert tree > children * PAYLOAD  # every payload is still held by the tree
    assert bounded < children * PAYLOAD / 10, f"bounded mode retained {bounded:,} bytes"


def test_bounded_memory_does_not_grow_with_trace_length(tmp_path):
    short = _retained_bytes(tmp_path, "bounded", 500)
    long = _retained_bytes(tmp_path, "bounded", 2000)
    # 1,500 more children (15 MB of payloads) may add only noise, not payloads.
    assert long - short < 50 * PAYLOAD, f"500 children: {short:,} bytes; 2000 children: {long:,} bytes"

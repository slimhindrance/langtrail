# Copyright 2026 Chris Lindeman
# SPDX-License-Identifier: Apache-2.0

"""The call map and the component pages: which component calls which, and what goes in and out of each."""

import http.client
import json
import re
import threading
from urllib.parse import quote

from langtrail import current_run, ledger_context, record, step
from langtrail.cli import main
from langtrail.viewer import callmap, render
from langtrail.viewer.server import make_server

XSS = '<script>alert("x")</script>'
PROJECT = "agents"


# ------------------------------------------------------------------ workload
@record("llm", name="small.model", metadata={"provider": "ollama", "model": "llama3.1:8b"})
def small_model(prompt):
    return {"content": f"[small] {prompt}", "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}}


@record("llm", name="big.model", metadata={"provider": "amazon_bedrock", "model": "nova"})
def big_model(prompt):
    if "impossible" in prompt:
        raise RuntimeError("model refused: cannot be grounded")
    return {"content": f"[big] {prompt}", "usage": {"input_tokens": 70, "output_tokens": 30, "total_tokens": 100}}


@record("retriever")
def search(query, top_k=2):
    return [{"id": f"doc-{i}", "text": f"passage {i} about {query}"} for i in range(top_k)]


@record(name="planner")
def planner(question):
    return {"steps": ["search", "write"], "notes": small_model(f"plan: {question}")["content"]}


@record(name="researcher")
def researcher(question):
    documents = search(question)
    if "broad" in question:
        documents += search(question + " background", top_k=1)
    return {"documents": documents, "summary": small_model(f"summarise {len(documents)} documents")["content"]}


@record(name="writer")
def writer(question, research):
    return {"draft": big_model(f"answer {question} using {research['summary']}")["content"]}


@record(name="orchestrator")
def orchestrator(question):
    planner(question)
    research = researcher(question)
    with step("write up"):
        return writer(question, research)


QUESTIONS = ["what changed?", "a broad overview", "the impossible one", 'who said "no"?']


def run_agents(ledger, project=PROJECT, questions=QUESTIONS):
    with ledger_context(project=project, ledger=ledger):
        for question in questions:
            try:
                orchestrator(question)
            except RuntimeError:
                pass
    ledger.flush()
    return ledger.store.query_one("SELECT id FROM projects WHERE name = ?", (project,))["id"]


# --------------------------------------------------------------- aggregation
def test_the_map_counts_who_calls_whom(ledger):
    cm = callmap.build(ledger.store, run_agents(ledger))
    assert (cm.traces, cm.total_traces, cm.runs) == (4, 4, 37) and not cm.truncated
    c = cm.components
    assert set(c) == {"orchestrator", "planner", "researcher", "write up", "writer", "small.model", "big.model", "search"}
    assert {name: c[name].calls for name in c} == {
        "orchestrator": 4, "planner": 4, "researcher": 4, "write up": 4, "writer": 4,
        "small.model": 8, "big.model": 4, "search": 5,
    }
    assert c["orchestrator"].callers == {None: 4} and c["orchestrator"].callees == {"planner": 4, "researcher": 4, "write up": 4}
    assert c["small.model"].callers == {"planner": 4, "researcher": 4} and not c["small.model"].callees
    assert c["search"].callers == {"researcher": 5} and c["writer"].callers == {"write up": 4}
    assert (c["small.model"].kind, c["search"].kind, c["planner"].kind) == ("llm", "retriever", "chain")

    # A failure counts against the component that failed and everything that was waiting on it.
    assert {name for name in c if c[name].errors} == {"big.model", "writer", "write up", "orchestrator"}
    assert all(c[name].errors == 1 for name in ("big.model", "writer", "write up", "orchestrator"))

    # Tokens are a component's own model calls plus those of everything it called.
    assert c["small.model"].tokens == 8 * 15 and c["big.model"].tokens == 3 * 100
    assert c["planner"].tokens == 4 * 15 and c["researcher"].tokens == 4 * 15 and c["search"].tokens == 0
    assert c["writer"].tokens == c["write up"].tokens == 300
    assert c["orchestrator"].tokens == 8 * 15 + 300
    assert all(stats.median is not None and stats.median >= 0 for stats in c.values())

    tree = [(p.depth, p.name, p.caller, p.calls) for p in cm.tree()]
    assert tree == [
        (0, "orchestrator", None, 4),
        (1, "planner", "orchestrator", 4),
        (2, "small.model", "planner", 4),
        (1, "researcher", "orchestrator", 4),
        (2, "search", "researcher", 5),
        (2, "small.model", "researcher", 4),
        (1, "write up", "orchestrator", 4),
        (2, "writer", "write up", 4),
        (3, "big.model", "writer", 4),
    ]


def test_the_map_uses_only_the_latest_traces_when_asked(ledger):
    project_id = run_agents(ledger)
    cm = callmap.build(ledger.store, project_id, traces=1)
    assert (cm.traces, cm.total_traces) == (1, 4) and cm.components["orchestrator"].calls == 1
    assert callmap.build(ledger.store, project_id, traces=0).traces == 1  # never fewer than one
    page = callmap.page_map(ledger.store, PROJECT, traces=1)
    assert "the latest 1 of 4 traces" in page and "use the latest 500" in page
    assert "all 4 traces" in callmap.page_map(ledger.store, PROJECT)
    empty = callmap.build(ledger.store, "no-such-project-id")
    assert empty.runs == 0 and list(empty.tree()) == [] and callmap.text_tree(empty) == "nothing recorded yet"


def test_a_run_whose_caller_was_not_recorded_here_is_an_entry_point(ledger):
    """As when another process, or another project, made the call."""
    project_id = run_agents(ledger)
    ledger.store.execute("DELETE FROM runs WHERE name = 'orchestrator'")
    cm = callmap.build(ledger.store, project_id)
    assert set(cm.roots) == {"planner", "researcher", "write up"}
    assert cm.components["planner"].callers == {None: 4}
    assert "orchestrator" not in cm.components


def test_a_call_handed_to_another_process_is_one_hand_off(ledger):
    """The caller passes ``to_headers()`` along; the other side records under it with ``parent=``."""

    @record(name="worker")
    def worker(job):
        return small_model(f"work on {job}")["content"]

    @record(name="dispatcher")
    def dispatcher(job):
        return current_run().to_headers()  # what would travel with the request

    with ledger_context(project="split", ledger=ledger):
        headers = dispatcher("job-1")
    # ... and in the other process, with no run of its own in progress:
    with ledger_context(project="split", ledger=ledger, parent=headers):
        worker("job-1")
    ledger.flush()
    project_id = ledger.store.query_one("SELECT id FROM projects WHERE name = 'split'")["id"]
    cm = callmap.build(ledger.store, project_id)
    assert cm.traces == 1  # one trace, not two
    assert [(p.depth, p.name) for p in cm.tree()] == [(0, "dispatcher"), (1, "worker"), (2, "small.model")]
    assert cm.components["worker"].callers == {"dispatcher": 1} and cm.components["dispatcher"].tokens == 15
    assert len(callmap.component_calls(ledger.store, project_id, "worker", caller="dispatcher")) == 1


def test_loops_and_deep_recursion_end(ledger):
    @record(name="agent")
    def agent(n):
        return tool(n) if n else "done"

    @record("tool", name="tool")
    def tool(n):
        return agent(n - 1)

    @record(name="countdown")
    def countdown(n):
        return countdown(n - 1) if n else 0

    with ledger_context(project="loops", ledger=ledger):
        agent(3)
        countdown(30)
    ledger.flush()
    project_id = ledger.store.query_one("SELECT id FROM projects WHERE name = 'loops'")["id"]
    cm = callmap.build(ledger.store, project_id)
    assert cm.components["agent"].calls == 4 and cm.components["tool"].calls == 3
    assert cm.components["agent"].callers == {None: 1, "tool": 3}
    assert cm.components["countdown"].calls == 31 and cm.components["countdown"].callers == {None: 1, "countdown": 30}
    assert cm.truncated and max(p.depth for p in cm.tree()) == callmap.MAX_DEPTH - 1  # the rows stop; the counts do not

    page = callmap.page_map(ledger.store, "loops")
    assert page.count('class="box"') == 3 and page.count('class="edge"') == 1  # agent calls tool
    assert page.count('class="edge back"') == 1 and "tool calls back to agent" in page  # and tool calls agent again
    assert "countdown ↻" in page  # a component that calls itself
    assert "nested too deeply" in page


def test_too_many_components_for_a_picture_still_get_the_tables(ledger, monkeypatch):
    project_id = run_agents(ledger)
    monkeypatch.setattr(callmap, "MAX_DRAWN", 3)
    assert callmap.diagram(callmap.build(ledger.store, project_id), PROJECT) == ""
    page = callmap.page_map(ledger.store, PROJECT)
    assert "<svg" not in page and "too many components to draw" in page and "small.model" in page
    monkeypatch.undo()
    monkeypatch.setattr(callmap, "MAX_LAYERS", 2)
    assert "<svg" not in callmap.page_map(ledger.store, PROJECT)
    monkeypatch.undo()
    monkeypatch.setattr(callmap, "MAX_POSITIONS", 4)
    cm = callmap.build(ledger.store, project_id)
    assert cm.truncated and len(list(cm.tree())) == 4 and cm.components["big.model"].calls == 4


# ------------------------------------------------------------------ map page
def test_map_page(ledger):
    run_agents(ledger)
    page = callmap.page_map(ledger.store, PROJECT)
    assert page.startswith("<!DOCTYPE html>") and "agents: call map" in page
    # One box per component, one arrow per caller and callee pair, each pointing to the right.
    assert page.count('class="box"') == 8 and page.count('class="edge"') == 8 and 'class="edge back"' not in page
    assert "researcher calls small.model: 4 calls" in page and "orchestrator calls write up: 4 calls" in page
    arrows = re.findall(r'<path class="edge" d="M([\d.]+) [\d.]+ [^"]*? ([\d.]+) [\d.]+"', page)
    assert len(arrows) == 8 and all(float(end) > float(start) for start, end in arrows)
    # The tree links each row to that hand-off; the component table links to every call.
    assert f'href="/projects/{PROJECT}/components/small.model?caller=planner"' in page
    assert f'href="/projects/{PROJECT}/components/small.model?caller=researcher"' in page
    assert f'href="/projects/{PROJECT}/components/orchestrator"' in page
    assert f'href="/projects/{PROJECT}/components/orchestrator?entry=1"' in page
    assert "1 (25%)" in page and "1 failed" in page
    # Like every viewer page: nothing from the network, and no script of its own.
    assert "http://" not in page and "https://" not in page and page.count("<script") == 1
    assert callmap.page_map(ledger.store, "no-such-project") is None


def test_pages_escape_names(ledger):
    @record(name=f"part{XSS}")
    def part(x):
        return {"echo": f"out{XSS}"}

    @record(name=f"whole{XSS}")
    def whole(x):
        return part(f"in{XSS}")

    project = f"proj{XSS}"
    with ledger_context(project=project, ledger=ledger):
        whole(1)
    ledger.flush()
    pages = [
        callmap.page_map(ledger.store, project),
        callmap.page_component(ledger.store, project, f"part{XSS}"),
        callmap.page_component(ledger.store, project, f"part{XSS}", caller=f"whole{XSS}", q=f"in{XSS}"),
        callmap.page_component(ledger.store, project, f"part{XSS}", q=XSS, caller=XSS),
    ]
    for page in pages:
        assert page is not None and "<script>alert" not in page and "&lt;script&gt;alert" in page
    assert quote(f"part{XSS}", safe="") in pages[0]  # names go into links percent-encoded
    assert "out&lt;script&gt;" in pages[2]  # the filtered page found the call


# ------------------------------------------------------------ component page
def test_component_page_shows_what_went_in_and_what_came_out(ledger):
    run_agents(ledger)
    page = callmap.page_component(ledger.store, PROJECT, "writer")
    assert "What went in" in page and "What came out" in page
    assert "[big] answer what changed? using [small] summarise 2 documents" in page  # an output
    assert "&quot;question&quot;: &quot;a broad overview&quot;" in page  # an input
    assert "model refused: cannot be grounded" in page and '<span class="badge err">error</span>' in page
    assert page.count("<tr>") == 1 + 4  # the header and four calls
    assert 'Called by:</span> <a href="/projects/agents/components/writer?caller=write+up">write up' in page
    assert 'Calls:</span> <a href="/projects/agents/components/big.model?caller=writer">big.model' in page
    # Every row leads to that run in its trace.
    run = ledger.store.query_one("SELECT id, trace_id FROM runs WHERE name = 'writer' LIMIT 1")
    assert f'href="/traces/{run["trace_id"]}#run-{run["id"]}"' in page
    assert "http://" not in page and "https://" not in page

    assert callmap.page_component(ledger.store, PROJECT, "no-such-component") is None
    assert callmap.page_component(ledger.store, "no-such-project", "writer") is None


def test_component_page_filters(ledger):
    project_id = run_agents(ledger)
    store = ledger.store

    def calls(component, **filters):
        return callmap.component_calls(store, project_id, component, **filters)

    assert len(calls("small.model")) == 8
    assert len(calls("small.model", caller="planner")) == 4 and len(calls("small.model", caller="writer")) == 0
    assert {r["caller"] for r in calls("small.model", caller="researcher")} == {"researcher"}
    assert len(calls("orchestrator", entry=True)) == 4 and len(calls("planner", entry=True)) == 0
    assert len(calls("writer", errors=True)) == 1 and len(calls("planner", errors=True)) == 0
    # Text is looked for in inputs, outputs and errors, including text that JSON stores escaped.
    assert len(calls("planner", q="broad")) == 1 and len(calls("planner", q="BROAD")) == 1
    assert len(calls("planner", q='said "no"')) == 1
    assert len(calls("writer", q="cannot be grounded")) == 1
    assert len(calls("planner", q="100%")) == 0 and len(calls("planner", q="_")) == 0  # not wildcards
    assert len(calls("small.model", limit=3)) == 3 and len(calls("small.model", limit=3, offset=6)) == 2
    starts = [r["start_time"] for r in calls("small.model")]
    assert starts == sorted(starts, reverse=True)

    page = callmap.page_component(store, PROJECT, "small.model", caller="planner", errors=True, q="zzz")
    assert "No calls match." in page
    assert "called by <b>planner</b>, that failed, mentioning <b>zzz</b>" in page and "show all</a>" in page
    page = callmap.page_component(store, PROJECT, "small.model", limit=3)
    assert page.count("<tr>") == 1 + 3 and "older</a>" in page and "newer</a>" not in page
    assert "components/small.model?offset=3" in page
    page = callmap.page_component(store, PROJECT, "small.model", limit=3, offset=6)
    assert page.count("<tr>") == 1 + 2 and "newer</a>" in page and "older</a>" not in page
    assert "plan: " in callmap.page_component(store, PROJECT, "small.model", caller="planner")
    assert "summarise" not in callmap.page_component(store, PROJECT, "small.model", caller="planner")


def test_long_values_are_cut_short_with_the_rest_one_click_away(ledger):
    @record(name="bulky")
    def bulky(text):
        return {"echo": text}

    with ledger_context(project="bulk", ledger=ledger):
        bulky("short")
        bulky("x" * 3000)
        bulky("y" * 50_000)
    ledger.flush()
    page = callmap.page_component(ledger.store, "bulk", "bulky")
    assert '<pre>{&quot;text&quot;: &quot;short&quot;}</pre>' in page  # short values stay on one line
    assert "all 3,0" in page and page.count("<details>") == 4  # two long inputs and two long outputs
    assert f"The first {callmap.FULL:,} characters; the trace has all of it." in page
    assert "y" * (callmap.FULL + 1) not in page and "x" * 2900 in page


def test_hidden_inputs_show_as_empty(tmp_path):
    from langtrail import Ledger

    ledger = Ledger(db_path=tmp_path / "hidden.db", hide_inputs=True, hide_outputs=True)
    run_agents(ledger)
    page = callmap.page_component(ledger.store, PROJECT, "writer")
    assert page.count('<span class="muted">empty</span>') >= 4 and "what changed" not in page


# ------------------------------------------------------------ routes and CLI
def test_routes_and_links(ledger):
    run_agents(ledger)
    trace_id = ledger.store.query_one("SELECT trace_id FROM runs LIMIT 1")["trace_id"]
    server = make_server(ledger.store, port=0)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        def get(path):
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request("GET", path)
            response = conn.getresponse()
            return response.status, dict(response.getheaders()), response.read().decode()

        status, headers, page = get(f"/projects/{PROJECT}/map")
        assert status == 200 and "call map" in page and "default-src 'none'" in headers["Content-Security-Policy"]
        assert "the latest 2 of 4 traces" in get(f"/projects/{PROJECT}/map?traces=2")[2]
        assert get(f"/projects/{PROJECT}/map?traces=nonsense")[0] == 200
        status, _, page = get(f"/projects/{PROJECT}/components/small.model?caller=planner")
        assert status == 200 and "called by <b>planner</b>" in page and page.count("<tr>") == 1 + 4
        status, _, page = get(f"/projects/{PROJECT}/components/writer?errors=1&q=grounded")
        assert status == 200 and page.count("<tr>") == 1 + 1
        assert get(f"/projects/{PROJECT}/components/orchestrator?entry=1")[0] == 200
        assert get(f"/projects/{PROJECT}/components/{quote('write up')}")[0] == 200
        for missing in (f"/projects/{PROJECT}/components/nope", "/projects/nope/map", "/projects/nope/components/writer",
                        f"/projects/{PROJECT}/map/extra", f"/projects/{PROJECT}/components", f"/projects/{PROJECT}/other"):
            assert get(missing)[0] == 404, missing

        # The pages are reachable from the ones that were already there.
        assert f'<a href="/projects/{PROJECT}/map">call map</a>' in get(f"/projects/{PROJECT}")[2]
        trace_page = get(f"/traces/{trace_id}")[2]
        assert f'href="/projects/{PROJECT}/components/orchestrator">every call of orchestrator</a>' in trace_page
        # An exported trace is a file on its own, with no server behind it, so it gets no such links.
        exported = get(f"/export/{trace_id}")[2]
        assert "every call of" not in exported and "/components/" not in exported
    finally:
        server.shutdown()
        server.server_close()


def test_map_command(ledger, isolated_db, capsys):
    run_agents(ledger)
    assert main(["--db", str(isolated_db), "map", PROJECT]) == 0
    lines = capsys.readouterr().out.rstrip().splitlines()
    assert lines[0].startswith("orchestrator") and "4 calls" in lines[0] and "1 failed" in lines[0] and "420 tok" in lines[0]
    assert [line[: len(line) - len(line.lstrip())] for line in lines] == ["", "  ", "    ", "  ", "    ", "    ", "  ", "    ", "      "]
    assert lines[2].lstrip().startswith("small.model") and " llm " in lines[2]
    assert main(["--db", str(isolated_db), "map", PROJECT, "--traces", "2"]) == 0
    assert "(from the latest 2 of 4 traces; --traces N to change)" in capsys.readouterr().out
    assert main(["--db", str(isolated_db), "map", PROJECT, "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert rows[0] == {"component": "orchestrator", "kind": "chain", "depth": 0, "called_by": None, "calls": 4,
                       "failed": 1, "median_seconds": rows[0]["median_seconds"], "tokens": 420}
    assert [r["component"] for r in rows][-1] == "big.model" and rows[-1]["called_by"] == "writer"
    assert main(["--db", str(isolated_db), "map", "no-such-project"]) == 1
    assert "not found" in capsys.readouterr().err


def test_static_run_details_have_no_links(ledger):
    run_agents(ledger)
    trace_id = ledger.store.query_one("SELECT trace_id FROM runs LIMIT 1")["trace_id"]
    assert "every call of" in render.page_trace(ledger.store, trace_id)
    assert "every call of" not in render.page_trace(ledger.store, trace_id, static=True)

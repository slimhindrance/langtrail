# Copyright 2026 Chris Lindeman
# SPDX-License-Identifier: Apache-2.0

"""The opt-in collector: a ledger with an endpoint, ``langtrail collect`` and ``langtrail push``.

Every test talks to a real collector over a real socket on 127.0.0.1; nothing
leaves the machine. The TLS tests make their own certificates with the
``openssl`` command and are skipped where it is missing.
"""

import http.client
import json
import logging
import os
import socket
import ssl
import subprocess
import sys
import threading
import time
import uuid

import pytest

import langtrail
from langtrail import Attachment, Ledger, ledger_context, record, step, wire
from langtrail.cli import main
from langtrail.collector import make_collector
from langtrail.store import Store
from tests.collector_helpers import free_port, https_request, run_names, running_collector, wait_for


# ------------------------------------------------------------------ fixtures
@pytest.fixture
def collector(tmp_path):
    with running_collector(tmp_path / "collector.db") as (server, store, port):
        yield store, f"http://127.0.0.1:{port}"


@pytest.fixture
def ledgers(tmp_path):
    """Make ledgers that are closed when the test ends, so no sender thread outlives it."""
    made = []

    def make(name="app.db", **kwargs):
        ledger = Ledger(db_path=tmp_path / name, **kwargs)
        made.append(ledger)
        return ledger

    yield make
    for ledger in made:
        ledger.flush()
        if ledger._forwarder is not None:
            ledger._forwarder.close()
            ledger._forwarder = None  # nothing left for the exit hook to send (or warn about)


# ------------------------------------------------------------------ workload
@record("llm", name="model.call", metadata={"provider": "ollama", "model": "llama3.2"})
def model_call(prompt: str) -> dict:
    return {"content": prompt.upper(), "usage": {"input_tokens": 5, "output_tokens": 2, "total_tokens": 7}}


@record(project="checkout")
def handle(question: str, doc: Attachment = None) -> str:
    with step("draft"):
        model_call(question)
    return "done"


@record(project="checkout")
def broken() -> None:
    raise RuntimeError("boom")


def workload(ledger):
    """Three traces' worth of runs in project ``checkout``, one with an attachment and one that fails."""
    with ledger_context(ledger=ledger):
        handle("hello", Attachment("text/plain", b"attached bytes"))
        handle("again")
        with pytest.raises(RuntimeError):
            broken()
    ledger.flush()


def rows(store, table="runs"):
    return {r["id"]: r for r in store.query(f"SELECT * FROM {table}")}


# ------------------------------------------------- the default stays local
def test_without_an_endpoint_nothing_changes(tmp_path):
    """No endpoint: no network modules are imported, no outbox table is created."""
    code = (
        "import sys, sqlite3, langtrail\n"
        "from langtrail import record\n"
        "@record\n"
        "def f(x):\n"
        "    return x\n"
        "f(1)\n"
        "ledger = langtrail.default_ledger()\n"
        "ledger.flush()\n"
        "assert ledger.flush_remote() == 0\n"
        "loaded = [m for m in ('http.client', 'http.server', 'urllib.request', 'tomllib', 'langtrail.remote',"
        " 'langtrail.collector', 'langtrail.wire', 'langtrail._net', 'langtrail.access', 'langtrail.audit')"
        " if m in sys.modules]\n"
        "tables = [r[0] for r in sqlite3.connect(sys.argv[1]).execute(\"SELECT name FROM sqlite_master WHERE type='table'\")]\n"
        "print(loaded, 'outbox' in tables, len(tables))\n"
    )
    db = tmp_path / "local.db"
    env = {k: v for k, v in os.environ.items() if not k.startswith("LANGTRAIL_")}
    env["LANGTRAIL_DB"] = str(db)
    out = subprocess.run([sys.executable, "-c", code, str(db)], capture_output=True, text=True, check=True, env=env)
    assert out.stdout.split() == ["[]", "False", "7"]  # the same seven tables as before, and no outbox


def test_local_database_schema_is_unchanged(ledger):
    @record
    def f():
        return 1

    f()
    ledger.flush()
    assert not ledger.store.has_outbox()
    assert ledger._forwarder is None


# --------------------------------------------------------------- end to end
def test_records_reach_the_collector(collector, ledgers):
    central, url = collector
    ledger = ledgers(endpoint=url)
    workload(ledger)
    assert ledger.flush_remote(10) == 0

    local, remote = rows(ledger.store), rows(central)
    assert set(local) == set(remote) and len(local) == 7
    for run_id, mine in local.items():
        theirs = remote[run_id]
        for column in ("name", "kind", "start_time", "end_time", "inputs", "outputs", "error", "tags", "parent_id",
                       "trace_id", "order_key", "input_tokens", "output_tokens", "total_tokens", "provider", "model"):
            assert theirs[column] == mine[column], column
        mine_extra, theirs_extra = json.loads(mine["extra"]), json.loads(theirs["extra"])
        source = theirs_extra.pop("source")
        assert theirs_extra == mine_extra  # the collector adds where the run came from and changes nothing else
        assert source["host"] == socket.gethostname() and source["address"] == "127.0.0.1"
        assert "certificate" not in source  # no TLS here, so no verified identity
    assert "source" not in json.loads(next(iter(local.values()))["extra"])  # the local record is as before

    # Projects travel by name: each database has its own ids.
    assert run_names(central, "checkout") == run_names(ledger.store, "checkout")
    assert central.query_one("SELECT id FROM projects WHERE name = 'checkout'")["id"] != ledger.read_project("checkout").id

    attachment = central.query_one("SELECT mime_type, data FROM attachments")
    assert attachment["mime_type"] == "text/plain" and bytes(attachment["data"]) == b"attached bytes"
    failed = [r for r in remote.values() if r["name"] == "broken"]
    assert "RuntimeError" in failed[0]["error"] and "boom" in failed[0]["error"]
    assert ledger.store.outbox_count() == 0


def test_feedback_reaches_the_collector(collector, ledgers):
    central, url = collector
    ledger = ledgers(endpoint=url)
    workload(ledger)
    run = next(ledger.list_runs(name="handle"))
    ledger.create_feedback(run.id, key="helpful", score=1, comment="yes", value={"why": "clear"})
    project = ledger.read_project("checkout")
    ledger.create_feedback(key="overall", score=0.5, project_id=project.id)  # feedback on a whole project
    assert ledger.flush_remote(10) == 0

    feedback = {f["key"]: f for f in central.query("SELECT * FROM feedback")}
    assert feedback["helpful"]["run_id"] == str(run.id) and feedback["helpful"]["score"] == 1.0
    assert json.loads(feedback["helpful"]["value"]) == {"why": "clear"}
    central_project = central.query_one("SELECT id FROM projects WHERE name = 'checkout'")["id"]
    assert feedback["overall"]["project_id"] == central_project != str(project.id)


def test_two_hosts_share_one_collector(collector, ledgers):
    central, url = collector
    first, second = ledgers("host-a.db", endpoint=url), ledgers("host-b.db", endpoint=url)
    workload(first)
    workload(second)
    assert first.flush_remote(10) == 0 and second.flush_remote(10) == 0
    assert len(rows(central)) == 14
    assert set(rows(central)) == set(rows(first.store)) | set(rows(second.store))
    assert central.query_one("SELECT COUNT(*) AS n FROM projects")["n"] == 1  # one project, by name
    # The viewer pages work on the collector's database.
    from langtrail.viewer import render

    trace_id = next(iter(rows(central).values()))["trace_id"]
    page = render.page_trace(central, trace_id)
    assert ">source<" in page and socket.gethostname() in page
    assert "http://" not in page and "https://" not in page


def test_endpoint_from_the_environment(collector, monkeypatch, isolated_db):
    central, url = collector
    monkeypatch.setenv("LANGTRAIL_ENDPOINT", url)

    @record
    def from_env():
        return 1

    from_env()
    ledger = langtrail.default_ledger()
    try:
        assert ledger.flush_remote(10) == 0
        assert run_names(central) == ["from_env"]
        # An explicit empty endpoint keeps a ledger local whatever the environment says.
        assert Ledger(db_path=isolated_db.parent / "other.db", endpoint="")._forwarder is None
    finally:
        ledger._forwarder.close()


def test_hidden_inputs_and_outputs_never_leave_the_process(collector, ledgers):
    central, url = collector
    ledger = ledgers(endpoint=url, hide_inputs=True, hide_outputs=lambda outputs: {"redacted": True})
    workload(ledger)
    assert ledger.flush_remote(10) == 0
    for row in rows(central).values():
        assert row["inputs"] == "{}"
        assert row["outputs"] is None or json.loads(row["outputs"]) == {"redacted": True}
    assert "hello" not in json.dumps([dict(r) for r in central.query("SELECT inputs, outputs FROM runs")])


def test_sampled_out_traces_are_not_sent(collector, ledgers):
    central, url = collector
    ledger = ledgers(endpoint=url, sampling_rate=0.0)
    workload(ledger)
    assert ledger.flush_remote(10) == 0
    assert len(rows(ledger.store)) == 0 and len(rows(central)) == 0


# ------------------------------------------------------ outages and recovery
def test_an_unreachable_collector_loses_nothing(tmp_path, ledgers, caplog):
    port = free_port()
    ledger = ledgers(endpoint=f"http://127.0.0.1:{port}")
    with caplog.at_level(logging.WARNING, logger="langtrail.remote"):
        started = time.monotonic()
        workload(ledger)
        waiting = ledger.flush_remote(10)
        assert time.monotonic() - started < 5  # gives up early instead of waiting out the timeout
    assert waiting == 14  # seven runs, each queued as a create and an update
    assert len(rows(ledger.store)) == 7  # the local record is complete regardless
    warnings = [r.getMessage() for r in caplog.records if "cannot deliver" in r.getMessage()]
    assert len(warnings) == 1 and "kept in the local outbox" in warnings[0]  # said once, not per record
    assert "hello" not in caplog.text and "attached" not in caplog.text  # logs never carry record content

    with running_collector(tmp_path / "collector.db", port=port) as (_, central, _port):
        assert ledger.flush_remote(10) == 0
        assert set(rows(central)) == set(rows(ledger.store))
        finished = [r for r in rows(central).values() if r["end_time"]]
        assert len(finished) == 7  # updates arrived after their creates, in order


def test_flush_judges_by_an_attempt_made_after_it_was_called(tmp_path, ledgers):
    """An attempt already failing when the collector comes back must not make ``flush_remote`` give up."""
    port = free_port()
    ledger = ledgers(endpoint=f"http://127.0.0.1:{port}")
    forwarder = ledger._forwarder
    real, calls = forwarder._pump_once, []
    under_way, let_it_fail = threading.Event(), threading.Event()

    def pump():
        calls.append(1)
        if len(calls) == 1:  # the attempt that is in flight while the collector is still down
            under_way.set()
            let_it_fail.wait(5)
            return "failed"
        return real()

    forwarder._pump_once = pump
    workload(ledger)
    assert under_way.wait(5)
    with running_collector(tmp_path / "collector.db", port=port) as (_, central, _port):
        threading.Timer(0.2, let_it_fail.set).start()
        assert ledger.flush_remote(10) == 0  # not the stale failure: the attempt that followed it
        assert len(rows(central)) == 7 and len(calls) >= 2


def test_records_left_by_an_earlier_run_are_sent_by_the_next(tmp_path, ledgers):
    port = free_port()
    first = ledgers(endpoint=f"http://127.0.0.1:{port}")
    workload(first)
    assert first.flush_remote(1) > 0
    first.cleanup()  # the process "ends" with records still waiting

    with running_collector(tmp_path / "collector.db", port=port) as (_, central, _port):
        second = ledgers(endpoint=f"http://127.0.0.1:{port}")  # same database file, a later run
        assert wait_for(lambda: second.store.outbox_count() == 0)  # sent without recording anything new
        assert len(rows(central)) == 7


def test_only_one_sender_per_database(collector, ledgers):
    """Two processes sharing a database must not interleave: one holds the lease, the other stands by."""
    central, url = collector
    ledger = ledgers(endpoint=url)
    forwarder = ledger._forwarder
    forwarder.close()  # drive it by hand
    store = ledger.store
    assert store.lease_acquire("another-process", 30)
    workload(ledger)
    assert forwarder._pump_once() == "standby" and len(rows(central)) == 0
    assert not store.lease_acquire(forwarder.owner, 30)
    store.lease_release("another-process")
    assert forwarder._pump_once() == "sent"
    assert forwarder._pump_once() == "empty" and len(rows(central)) == 7
    # A holder that died is replaced once its lease runs out.
    assert store.lease_acquire("crashed", 0.05)
    assert not store.lease_acquire("next", 30)
    time.sleep(0.1)
    assert store.lease_acquire("next", 30)


def test_a_refused_record_does_not_block_the_queue(tmp_path, ledgers, caplog):
    with running_collector(tmp_path / "collector.db", max_body=20_000) as (_, central, port):
        ledger = ledgers(endpoint=f"http://127.0.0.1:{port}")

        @record
        def small(x):
            return x

        @record
        def huge(blob):
            return 1

        with ledger_context(ledger=ledger), caplog.at_level(logging.ERROR, logger="langtrail.remote"):
            small(1)
            huge("x" * 50_000)
            small(2)
            assert ledger.flush_remote(10) == 0
        assert run_names(central) == ["small", "small"]
        assert run_names(ledger.store) == ["huge", "small", "small"]  # still in the local record
        assert any("refused a record" in r.getMessage() for r in caplog.records)
        assert "xxxx" not in caplog.text


def test_an_idle_connection_closed_by_the_collector_is_reopened_quietly(tmp_path, ledgers, monkeypatch, caplog):
    monkeypatch.setattr("langtrail.collector.REQUEST_TIMEOUT", 0.2)
    with running_collector(tmp_path / "collector.db") as (_, central, port):
        ledger = ledgers(endpoint=f"http://127.0.0.1:{port}")
        with caplog.at_level(logging.INFO, logger="langtrail.remote"):
            workload(ledger)
            assert ledger.flush_remote(10) == 0
            time.sleep(0.6)  # the collector drops the kept-alive connection meanwhile
            workload(ledger)
            assert ledger.flush_remote(10) == 0
        assert len(rows(central)) == 14
        assert not caplog.records  # no outage reported, no backoff taken


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork()")
def test_a_forked_child_sends_for_itself(collector, tmp_path):
    """After fork() parent and child each send their own records, and nothing is sent twice or lost."""
    central, url = collector
    code = (
        "import os, sys\n"
        "import langtrail\n"
        "from langtrail import record\n"
        "@record\n"
        "def work(who):\n"
        "    return who\n"
        "work('before fork')\n"
        "ledger = langtrail.default_ledger()\n"
        "assert ledger.flush_remote(10) == 0\n"
        "parent_owner = ledger._forwarder.owner\n"
        "pid = os.fork()\n"
        "if pid == 0:\n"
        "    ok = ledger._forwarder.owner != parent_owner\n"
        "    work('child')\n"
        "    ok = ok and ledger.flush_remote(10) == 0\n"
        "    os._exit(0 if ok else 1)\n"
        "work('parent')\n"
        "assert ledger.flush_remote(10) == 0\n"
        "_, status = os.waitpid(pid, 0)\n"
        "sys.exit(os.waitstatus_to_exitcode(status))\n"
    )
    env = {k: v for k, v in os.environ.items() if not k.startswith("LANGTRAIL_")}
    env.update(LANGTRAIL_DB=str(tmp_path / "fork.db"), LANGTRAIL_ENDPOINT=url)
    done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    stored = rows(central)
    assert sorted(json.loads(r["inputs"])["who"] for r in stored.values()) == ["before fork", "child", "parent"]
    assert all(r["end_time"] for r in stored.values())
    assert Store(tmp_path / "fork.db").outbox_count() == 0


def test_exit_sends_what_is_waiting(collector, tmp_path):
    central, url = collector
    code = "from langtrail import record\n@record\ndef at_exit():\n    return 1\nat_exit()\n"
    env = {k: v for k, v in os.environ.items() if not k.startswith("LANGTRAIL_")}
    env.update(LANGTRAIL_DB=str(tmp_path / "exit.db"), LANGTRAIL_ENDPOINT=url)
    subprocess.run([sys.executable, "-c", code], check=True, env=env, capture_output=True)
    assert run_names(central) == ["at_exit"]
    assert rows(central)[next(iter(rows(central)))]["end_time"]


def test_exit_does_not_hang_when_the_collector_is_down(tmp_path):
    code = (
        "import logging; logging.basicConfig()\n"
        "from langtrail import record\n@record\ndef at_exit():\n    return 1\nat_exit()\n"
    )
    env = {k: v for k, v in os.environ.items() if not k.startswith("LANGTRAIL_")}
    env.update(LANGTRAIL_DB=str(tmp_path / "exit.db"), LANGTRAIL_ENDPOINT=f"http://127.0.0.1:{free_port()}")
    started = time.monotonic()
    done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=30)
    assert done.returncode == 0 and time.monotonic() - started < 4
    assert "have not reached the collector yet" in done.stderr and "langtrail push" in done.stderr
    assert Store(tmp_path / "exit.db").outbox_count() == 2


def test_collector_example(monkeypatch, tmp_path, capsys):
    """examples/07_collector.py: two services, one collector, all on loopback."""
    import runpy
    from pathlib import Path

    namespace = runpy.run_path(str(Path(__file__).resolve().parent.parent / "examples" / "07_collector.py"))
    monkeypatch.setitem(namespace["main"].__globals__, "HERE", tmp_path)
    monkeypatch.setitem(namespace["main"].__globals__, "COLLECTOR_DB", tmp_path / "collector.db")
    namespace["main"](serve=False)
    out = capsys.readouterr().out
    assert "(0 records still waiting)" in out and "http://127.0.0.1:" in out
    central = Store(tmp_path / "collector.db")
    assert sorted(p["name"] for p in central.query("SELECT name FROM projects")) == ["billing-worker", "search-api"]
    assert len(rows(central)) == 6 and len(rows(Store(tmp_path / "search-api.db"))) == 4


# -------------------------------------------------------------------- push
def test_push_sends_a_whole_local_database(collector, ledgers, capsys):
    central, url = collector
    ledger = ledgers("solo.db")  # recorded with no endpoint at all
    workload(ledger)
    run = next(ledger.list_runs(name="handle"))
    ledger.create_feedback(run.id, key="ok", score=1)
    ledger.flush()
    assert not ledger.store.has_outbox()

    assert main(["--db", str(ledger.db_path), "push", "--endpoint", url, "--check"]) == 0
    assert "reached the langtrail" in capsys.readouterr().out
    assert not ledger.store.has_outbox()  # checking changes nothing
    assert main(["--db", str(ledger.db_path.with_name("typo.db")), "push", "--endpoint", url]) == 2
    assert "no database at" in capsys.readouterr().err and not ledger.db_path.with_name("typo.db").exists()
    assert main(["--db", str(ledger.db_path), "push", "--endpoint", url, "--all"]) == 0
    out = capsys.readouterr().out
    assert "queued 8 records" in out and "0 still waiting" in out
    assert set(rows(central)) == set(rows(ledger.store))
    assert bytes(central.query_one("SELECT data FROM attachments")["data"]) == b"attached bytes"
    assert central.query_one("SELECT key FROM feedback")["key"] == "ok"
    # Sending the same records again changes nothing.
    before = rows(central)
    assert main(["--db", str(ledger.db_path), "push", "--endpoint", url, "--all"]) == 0
    after = rows(central)
    for run_id in before:
        a, b = dict(before[run_id]), dict(after[run_id])
        a_extra, b_extra = json.loads(a.pop("extra")), json.loads(b.pop("extra"))
        a_extra["source"].pop("received_at"), b_extra["source"].pop("received_at")
        assert a == b and a_extra == b_extra


def test_push_reports_what_it_could_not_send(tmp_path, ledgers, capsys, monkeypatch):
    port = free_port()
    ledger = ledgers(endpoint=f"http://127.0.0.1:{port}")
    workload(ledger)
    ledger.cleanup()
    assert main(["--db", str(ledger.db_path), "push"]) == 2  # no endpoint given anywhere
    assert "no collector given" in capsys.readouterr().err
    monkeypatch.setenv("LANGTRAIL_ENDPOINT", f"http://127.0.0.1:{port}")
    assert main(["--db", str(ledger.db_path), "push"]) == 1
    captured = capsys.readouterr()
    assert "sent 0 records" in captured.out and "could not be reached" in captured.err
    assert main(["--db", str(ledger.db_path), "push", "--check"]) == 2
    with running_collector(tmp_path / "collector.db", port=port) as (_, central, _port):
        assert main(["--db", str(ledger.db_path), "push"]) == 0
        assert "0 still waiting" in capsys.readouterr().out
        assert len(rows(central)) == 7


def test_prune_stays_local_even_with_an_endpoint_set(ledger, isolated_db, monkeypatch):
    @record
    def f():
        return 1

    f()
    ledger.flush()
    monkeypatch.setenv("LANGTRAIL_ENDPOINT", f"http://127.0.0.1:{free_port()}")
    assert main(["--db", str(isolated_db), "prune", "--older-than", "0"]) == 0
    assert not Store(isolated_db).has_outbox()


# ----------------------------------------------- what the collector accepts
def post(port, body, headers=None, path=wire.BATCH_PATH, conn=None):
    own = conn is None
    conn = conn or http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    data = body if isinstance(body, bytes) else json.dumps(body).encode()
    conn.request("POST", path, body=data, headers={"Content-Type": "application/json", **(headers or {})})
    response = conn.getresponse()
    payload = response.read()
    if own:
        conn.close()
    try:
        return response.status, json.loads(payload)
    except ValueError:
        return response.status, payload.decode()


def create_op(**row):
    run_id = str(uuid.uuid4())
    base = {"id": run_id, "trace_id": run_id, "order_key": "20260101T000000000000Z" + run_id, "name": "n", "kind": "chain",
            "start_time": "2026-01-01T00:00:00+00:00", "extra": "{}"}
    base.update(row)
    return {"kind": "run_create", "project": "p", "row": base}


def test_the_collector_checks_every_request(tmp_path):
    with running_collector(tmp_path / "collector.db", max_body=50_000) as (_, central, port):
        ok = {"v": 1, "client": {"host": "h"}, "ops": [create_op()]}
        assert post(port, ok) == (200, {"accepted": 1, "rejected": []})

        assert post(port, ok, headers={"Content-Type": "text/plain"})[0] == 415
        assert post(port, ok, headers={"Origin": "https://evil.example"})[0] == 403  # a web page, not a ledger
        assert post(port, ok, headers={"Host": "evil.example"})[0] == 403
        assert post(port, ok, path="/api/v1/other")[0] == 404
        assert post(port, b"{not json")[0] == 400
        assert post(port, b"[1, 2]")[0] == 400  # JSON, but not an object
        assert post(port, {**ok, "v": 2})[0] == 400
        assert post(port, {**ok, "ops": "x"})[0] == 400
        assert post(port, {**ok, "ops": [create_op()] * (wire.MAX_OPS + 1)})[0] in (400, 413)

        # One connection survives a refused oversized request and is still usable afterwards.
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        status, payload = post(port, {**ok, "ops": [create_op(inputs=json.dumps({"x": "y" * 60_000}))]}, conn=conn)
        assert status == 413 and "larger than this collector accepts" in payload["error"]
        assert post(port, ok, conn=conn)[0] == 200
        conn.close()

        # Bad records are refused one by one; the good ones in the same request are stored.
        good = create_op(name="good")
        bad = [
            create_op(id="not-a-uuid"),
            create_op(parent_id="nope"),
            create_op(tags="{not json"),
            create_op(tags='{"a": 1}'),  # must be an array
            create_op(extra="[]"),  # must be an object
            create_op(start_time="yesterday"),
            create_op(input_tokens="7"),
            create_op(project_id=str(uuid.uuid4())),  # ids are the collector's to assign
            create_op(surprise=1),
            {"kind": "run_create", "row": good["row"]},  # no project
            {"kind": "drop_table", "row": {}},
            {"kind": "run_update", "row": {"name": "no id"}},
            {"kind": "feedback", "row": {"id": str(uuid.uuid4())}},  # no key
            {**create_op(), "attachments": [{"name": "a.b", "mime_type": "text/plain", "data": "aGk="}]},
            {**create_op(), "attachments": [{"name": "a", "mime_type": "text/plain", "data": "not base64!"}]},
            "just a string",
        ]
        status, payload = post(port, {"v": 1, "ops": bad + [good]})
        assert status == 200 and payload["accepted"] == 1
        assert [r["index"] for r in payload["rejected"]] == list(range(len(bad)))
        assert all(isinstance(r["error"], str) and r["error"] for r in payload["rejected"])
        assert run_names(central) == ["good", "n"]

        # An update for a run the collector never saw is dropped, as it is locally.
        status, payload = post(port, {"v": 1, "ops": [{"kind": "run_update", "row": {"id": str(uuid.uuid4()), "outputs": "{}"}}]})
        assert status == 200 and payload["accepted"] == 1 and len(rows(central)) == 2

        # Reads: the viewer pages and a health check, with the viewer's security headers.
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("GET", "/")
        response = conn.getresponse()
        page = response.read().decode()
        assert response.status == 200 and "<!DOCTYPE html>" in page and "default-src 'none'" in response.getheader("Content-Security-Policy")
        conn.request("GET", wire.HEALTH_PATH)
        response = conn.getresponse()
        health = json.loads(response.read())
        assert health["service"] == "langtrail-collector" and health["version"] == langtrail.__version__ and health["client"] is None
        conn.request("GET", "/", headers={"Host": "evil.example"})
        response = conn.getresponse()
        response.read()
        assert response.status == 403
        conn.close()


def test_timestamps_are_normalised_and_source_is_the_collectors_word(tmp_path):
    with running_collector(tmp_path / "collector.db") as (_, central, port):
        forged = json.dumps({"source": {"certificate": "admin", "host": "trusted"}, "metadata": {"k": 1}})
        op = create_op(start_time="2026-01-01T00:00:00Z", extra=forged)
        assert post(port, {"v": 1, "client": {"host": "real-host"}, "ops": [op]})[0] == 200
        row = central.query_one("SELECT * FROM runs")
        assert row["start_time"] == "2026-01-01T00:00:00.000000+00:00"
        extra = json.loads(row["extra"])
        assert extra["metadata"] == {"k": 1}
        assert extra["source"]["host"] == "real-host" and "certificate" not in extra["source"]

        # The host name is whatever the sender says it is, so the viewer must escape it like any stored value.
        from langtrail.viewer import render

        evil = '<script>alert("x")</script>'
        op = create_op()
        assert post(port, {"v": 1, "client": {"host": evil}, "ops": [op]})[0] == 200
        page = render.page_trace(central, op["row"]["trace_id"])
        assert "<script>alert" not in page and "&lt;script&gt;alert" in page


def test_wire_round_trip_matches_what_the_store_takes(ledger):
    """What a ledger queues decodes to exactly what it stored."""
    captured = []
    original = ledger.store.write_batch

    def spy(ops, outbox=None):
        captured.extend(ops)
        return original(ops, outbox=outbox)

    ledger.store.write_batch = spy
    workload(ledger)
    conn = ledger.store.connect()
    assert len(captured) == 14
    for kind, payload in captured:
        decoded_kind, decoded = wire.decode_op(json.loads(wire.encode_op(conn, kind, payload)))
        assert decoded_kind == kind
        assert decoded["row"] == {k: v for k, v in payload["row"].items() if v is not None}
        assert decoded["attachments"] == list(payload.get("attachments") or [])
        if kind == "run_create":
            assert decoded["project"] == payload["project"]


# ------------------------------------------------- refusing unsafe settings
def test_the_collector_refuses_to_expose_records_by_accident(tmp_path, pki):
    store = Store(tmp_path / "collector.db")
    tls = {"tls_cert": pki.path("server.pem"), "tls_key": pki.path("server.key")}
    for options, message in [
        ({"host": "0.0.0.0"}, "without TLS"),
        ({"host": ""}, "without TLS"),
        ({"host": "192.0.2.10"}, "without TLS"),
        ({"host": "0.0.0.0", **tls}, "without client certificates"),
        ({"client_ca": pki.path("ca.pem")}, "--client-ca needs --tls-cert"),
        ({"tls_key": pki.path("server.key")}, "--tls-key needs --tls-cert"),
        ({**tls, "allow_cns": ["svc-a"]}, "--allow-cn needs --client-ca"),
        ({**tls, "client_crl": pki.path("crl.pem")}, "--client-crl needs --client-ca"),
        ({**tls, "client_ca": pki.path("ca.pem"), "allow_anonymous": True}, "contradict"),
        ({"tls_cert": str(tmp_path / "missing.pem")}, "file not found"),
        ({"tls_cert": pki.path("svc-a.pem"), "tls_key": pki.path("svc-a.enc.key")}, "never prompts for a passphrase"),
        ({"max_body": 0}, "must be positive"),
    ]:
        with pytest.raises(ValueError, match=message):
            make_collector(store, port=0, **options)
    # The same refusals from the command line: a message and exit status 2, no traceback.
    assert main(["--db", str(tmp_path / "never-created.db"), "collect", "--host", "0.0.0.0"]) == 2
    assert not (tmp_path / "never-created.db").exists()
    # Explicitly accepted: TLS without client certificates on a public address.
    server = make_collector(store, host="0.0.0.0", port=0, allow_anonymous=True, **tls)
    server.server_close()


def test_a_ledger_refuses_an_unsafe_endpoint(tmp_path, pki):
    for endpoint, message in [
        ("http://collector.example:8765", "without TLS"),
        ("http://192.0.2.10:8765", "without TLS"),
        ("ftp://collector.example", "must look like"),
        ("collector.example:8765", "must look like"),
        ("https://user:secret@collector.example", "user name or password"),
        ("https://collector.example/?token=1", "query or fragment"),
    ]:
        with pytest.raises(ValueError, match=message):
            Ledger(db_path=tmp_path / "x.db", endpoint=endpoint)
    with pytest.raises(ValueError, match="CA file not found"):
        Ledger(db_path=tmp_path / "x.db", endpoint="https://localhost:1", ca_file=str(tmp_path / "nope.pem"))
    with pytest.raises(ValueError, match="without a client certificate"):
        Ledger(db_path=tmp_path / "x.db", endpoint="https://localhost:1", client_key=pki.path("svc-a.key"))
    with pytest.raises(ValueError, match="never prompts for a passphrase"):
        Ledger(db_path=tmp_path / "x.db", endpoint="https://localhost:1", ca_file=pki.path("ca.pem"),
               client_cert=pki.path("svc-a.pem"), client_key=pki.path("svc-a.enc.key"))
    # Plain HTTP is fine for a collector on this machine.
    for endpoint in ("http://localhost:8765", "http://127.0.0.1:8765", "http://[::1]:8765"):
        Ledger(db_path=tmp_path / "ok.db", endpoint=endpoint)._forwarder.close()


# -------------------------------------------------------------- mutual TLS
def https_get(port, pki, client=None, path="/"):
    return https_request(port, pki, client=client, path=path)


def test_mutual_tls_end_to_end(tmp_path, ledgers, pki):
    with running_collector(tmp_path / "collector.db", **pki.server()) as (_, central, port):
        url = f"https://localhost:{port}"
        ledger = ledgers(endpoint=url, **pki.client("svc-a"))
        workload(ledger)
        assert ledger.flush_remote(10) == 0
        remote = rows(central)
        assert set(remote) == set(rows(ledger.store))
        for row in remote.values():
            assert json.loads(row["extra"])["source"]["certificate"] == "svc-a"  # the verified identity

        # A browser (or anything else) needs a certificate too, for reads as much as writes.
        status, page = https_get(port, pki, client="svc-b")
        assert status == 200 and "checkout" in page
        status, body = https_get(port, pki, client="svc-b", path=wire.HEALTH_PATH)
        assert json.loads(body)["client"] == "svc-b"
        with pytest.raises((ssl.SSLError, OSError)):
            https_get(port, pki, client=None)


@pytest.mark.parametrize(
    "client_options, why",
    [
        (lambda pki: {"ca_file": pki.path("ca.pem")}, "no client certificate"),
        (lambda pki: pki.client("stranger"), "a certificate from a CA the collector does not trust"),
        (lambda pki: pki.client("svc-a", ca="other-ca"), "the collector's own certificate is not trusted by the client"),
    ],
)
def test_mutual_tls_turns_away_the_wrong_parties(tmp_path, ledgers, pki, caplog, client_options, why):
    with running_collector(tmp_path / "collector.db", **pki.server()) as (_, central, port):
        ledger = ledgers(endpoint=f"https://localhost:{port}", **client_options(pki))
        with caplog.at_level(logging.WARNING, logger="langtrail.remote"):
            workload(ledger)
            assert ledger.flush_remote(10) > 0, why
        assert len(rows(central)) == 0, why
        assert len(rows(ledger.store)) == 7  # kept locally, waiting
        assert any("cannot deliver" in r.getMessage() for r in caplog.records)


def test_the_client_checks_the_collectors_name(tmp_path, ledgers, pki):
    """A certificate from the right CA but issued for another host name is not good enough."""
    options = pki.server(tls_cert=pki.path("elsewhere.pem"), tls_key=pki.path("elsewhere.key"))
    with running_collector(tmp_path / "collector.db", **options) as (_, central, port):
        ledger = ledgers(endpoint=f"https://localhost:{port}", **pki.client("svc-a"))
        workload(ledger)
        assert ledger.flush_remote(10) > 0 and len(rows(central)) == 0


def test_allow_list_and_revocation(tmp_path, ledgers, pki, capsys):
    options = pki.server(allow_cns=["svc-a"], client_crl=pki.path("crl.pem"))
    with running_collector(tmp_path / "collector.db", **options) as (_, central, port):
        url = f"https://localhost:{port}"
        allowed = ledgers("a.db", endpoint=url, **pki.client("svc-a"))
        workload(allowed)
        assert allowed.flush_remote(10) == 0 and len(rows(central)) == 7

        # A valid certificate that is not on the list: admitted by TLS, refused by the collector.
        unlisted = ledgers("b.db", endpoint=url, **pki.client("svc-b"))
        workload(unlisted)
        assert unlisted.flush_remote(10) > 0 and len(rows(central)) == 7
        assert https_get(port, pki, client="svc-b")[0] == 403
        assert https_get(port, pki, client="svc-b", path=wire.HEALTH_PATH)[0] == 403
        args = ["--db", str(unlisted.db_path), "push", "--endpoint", url, "--ca-file", pki.path("ca.pem"),
                "--client-cert", pki.path("svc-b.pem"), "--client-key", pki.path("svc-b.key")]
        assert main(args + ["--check"]) == 2 and "403" in capsys.readouterr().err

        # A revoked certificate does not get as far as a request.
        with pytest.raises((ssl.SSLError, OSError)):
            https_get(port, pki, client="revoked")
        revoked = ledgers("r.db", endpoint=url, **pki.client("revoked"))
        workload(revoked)
        assert revoked.flush_remote(10) > 0 and len(rows(central)) == 7


def test_a_silent_client_does_not_block_the_others(tmp_path, ledgers, pki):
    """The TLS handshake runs per connection, so a client that connects and says nothing holds up no one."""
    with running_collector(tmp_path / "collector.db", **pki.server()) as (_, central, port):
        silent = [socket.create_connection(("127.0.0.1", port), timeout=5) for _ in range(5)]
        try:
            started = time.monotonic()
            assert https_get(port, pki, client="svc-a")[0] == 200
            ledger = ledgers(endpoint=f"https://localhost:{port}", **pki.client("svc-a"))
            workload(ledger)
            assert ledger.flush_remote(10) == 0 and len(rows(central)) == 7
            assert time.monotonic() - started < 5
        finally:
            for sock in silent:
                sock.close()


def test_the_collector_command_serves_over_mutual_tls(tmp_path, pki):
    """``langtrail collect`` as a real process: starts, says who may connect, takes records, stops."""
    port = free_port()
    env = {k: v for k, v in os.environ.items() if not k.startswith("LANGTRAIL_")}
    command = [sys.executable, "-m", "langtrail.cli", "--db", str(tmp_path / "collector.db"), "collect",
               "--port", str(port), "--tls-cert", pki.path("server.pem"), "--tls-key", pki.path("server.key"),
               "--client-ca", pki.path("ca.pem"), "--allow-cn", "svc-a"]
    process = subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        def up():
            try:
                return https_get(port, pki, client="svc-a", path=wire.HEALTH_PATH)[0] == 200
            except OSError:
                return False

        assert wait_for(up, timeout=15)
        sender = Ledger(db_path=tmp_path / "app.db", endpoint=f"https://localhost:{port}", **pki.client("svc-a"))
        workload(sender)
        assert sender.flush_remote(10) == 0
        sender.cleanup()
    finally:
        process.terminate()
        out, err = process.communicate(timeout=10)
    assert f"https://127.0.0.1:{port}/" in out and "limited to: svc-a" in out
    assert "svc-a" in err and "POST /api/v1/batch" in err  # the access log names the certificate
    assert "hello" not in err and "attached" not in err  # and never the records
    assert len(rows(Store(tmp_path / "collector.db"))) == 7


def test_the_access_log_leaves_out_what_was_searched_for(collector, caplog):
    _store, url = collector
    port = int(url.rsplit(":", 1)[1])
    with caplog.at_level(logging.INFO, logger="langtrail.collector"):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("GET", "/projects/nothing?q=SEARCHED-FOR&errors=1")
        assert conn.getresponse().status == 404
        conn.close()
        with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:  # not a request line at all
            sock.sendall(b"NONSENSE SEARCHED-FOR one two three\r\n\r\n")
            assert b"400" in sock.recv(65536)
    lines = [r.getMessage() for r in caplog.records]
    assert any('"GET /projects/nothing HTTP/1.1" 404' in line for line in lines), lines
    assert any("code 400" in line for line in lines), lines
    assert "SEARCHED-FOR" not in caplog.text

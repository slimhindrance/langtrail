# Copyright 2026 Chris Lindeman
# SPDX-License-Identifier: Apache-2.0

"""A collector with an access policy: who may read and write what, and the audit log that records it.

Like ``test_collector.py`` these tests use a real collector over real mutual
TLS on 127.0.0.1, with certificates made by the ``openssl`` command.
"""

import json
import logging
import os
import signal
import sqlite3
import ssl
import subprocess
import sys
import uuid

import pytest

from langtrail import Ledger, access, audit, ledger_context, record, wire
from langtrail.cli import main
from langtrail.collector import make_collector
from langtrail.store import Store
from langtrail.viewer import render
from tests.collector_helpers import free_port, https_request, run_names, running_collector, wait_for

POLICY = """
[clients."svc-a"]
write = ["checkout"]

[clients."svc-b"]
write = ["billing-*"]
read = ["billing-*"]

[clients."reader"]
read = ["checkout"]

[clients."admin"]
admin = true
"""


# ------------------------------------------------------------------ fixtures
@pytest.fixture
def guarded(tmp_path, pki):
    """A collector with ``POLICY`` in force. Yields ``(store, port, policy_path)``."""
    policy_path = tmp_path / "access.toml"
    policy_path.write_text(POLICY)
    options = pki.server(access_file=str(policy_path))
    with running_collector(tmp_path / "collector.db", **options) as (_, store, port):
        yield store, port, policy_path


@pytest.fixture
def ledgers(tmp_path):
    made = []

    def make(name, **kwargs):
        ledger = Ledger(db_path=tmp_path / name, **kwargs)
        made.append(ledger)
        return ledger

    yield make
    for ledger in made:
        ledger.flush()
        if ledger._forwarder is not None:
            ledger._forwarder.close()
            ledger._forwarder = None


@record("llm", name="model.call", metadata={"provider": "ollama", "model": "secret-model"})
def model_call(prompt):
    return {"content": prompt.upper(), "usage": {"input_tokens": 5, "output_tokens": 2, "total_tokens": 7}}


@record
def handle(question):
    return model_call(question)["content"]


def send(ledger, project, *questions):
    with ledger_context(ledger=ledger, project=project):
        for question in questions:
            handle(question)
    return ledger.flush_remote(10)


def sender(ledgers, pki, port, name):
    return ledgers(f"{name}.db", endpoint=f"https://localhost:{port}", **pki.client(name))


def run_op(project, **row):
    run_id = str(uuid.uuid4())
    base = {"id": run_id, "trace_id": run_id, "order_key": "20260101T000000000000Z" + run_id, "name": "forged",
            "kind": "chain", "start_time": "2026-01-01T00:00:00+00:00", "extra": "{}", "inputs": '{"x":"overwritten"}'}
    base.update(row)
    return {"kind": "run_create", "project": project, "row": base}


def post(port, pki, client, *ops):
    status, text = https_request(port, pki, client=client, path=wire.BATCH_PATH, body={"v": 1, "ops": list(ops)})
    return status, json.loads(text)


def audit_rows(store, **where):
    rows = audit.entries(store, limit=10_000, oldest_first=True)
    return [r for r in rows if all(r[k] == v for k, v in where.items())]


# ------------------------------------------------------------ the policy file
def test_policy_grants_exactly_what_it_says():
    policy = access.Policy.parse(POLICY.encode())
    assert policy.can_write(["svc-a"], "checkout") and not policy.can_read(["svc-a"], "checkout")
    assert not policy.can_write(["svc-a"], "checkout-2") and not policy.can_write(["svc-a"], "billing-eu")
    assert policy.can_write(["svc-b"], "billing-eu") and policy.can_write(["svc-b"], "billing-")
    assert not policy.can_write(["svc-b"], "billing") and not policy.can_write(["svc-b"], "my-billing-eu")
    assert policy.can_read(["reader"], "checkout") and not policy.can_write(["reader"], "checkout")
    assert policy.is_admin(["admin"]) and policy.can_read(["admin"], "anything") and policy.can_write(["admin"], None)
    # Nothing is granted by default.
    assert not policy.known(["nobody"]) and not policy.can_read(["nobody"], "checkout")
    assert not policy.known([]) and not policy.can_read([], "checkout") and not policy.is_admin([])
    assert not policy.can_read(["reader"], None)  # a run with no project is an administrator's business
    assert policy.describe(["svc-b"]) == {"read": ["billing-*"], "write": ["billing-*"], "admin": False}
    assert len(policy.digest) == 64


def test_only_the_star_is_special_in_a_project_pattern():
    policy = access.Policy.parse(b'[clients.x]\nread = ["a.b", "team[1]", "pre*mid*end", "*"]\nwrite = ["x?"]')
    grant = policy.clients["x"]
    assert not access.Grant(read=("a.b",)).can_read("aXb") and access.Grant(read=("a.b",)).can_read("a.b")
    assert access.Grant(read=("team[1]",)).can_read("team[1]") and not access.Grant(read=("team[1]",)).can_read("team1")
    assert access.Grant(read=("pre*mid*end",)).can_read("pre-1-mid-2-end")
    assert not access.Grant(read=("pre*mid*end",)).can_read("pre-end")
    assert grant.can_write("x?") and not grant.can_write("xy")
    assert access.Grant(read=("*",)).can_read("line one\nline two")


@pytest.mark.parametrize(
    "text, message",
    [
        ("[clients", "not valid TOML"),
        ('[client."a"]\nread = ["x"]', "unknown top-level entries: client"),
        ('[clients."a"]\nraed = ["x"]', "unknown entries: raed"),
        ('[clients."a"]\nread = "x"', "must be a list of project names"),
        ('[clients."a"]\nwrite = ["x", 3]', "must be a list of project names"),
        ('[clients."a"]\nread = [""]', "must be a list of project names"),
        ('[clients."a"]\nadmin = "yes"', "must be true or false"),
        ('clients = ["a"]', "must be a table"),
        ('[clients]\na = true', "must be a table"),
        ('[clients.""]\nadmin = true', "empty name"),
    ],
)
def test_a_mistake_in_the_policy_is_an_error_not_a_guess(text, message):
    with pytest.raises(access.PolicyError, match=message):
        access.Policy.parse(text.encode())


def test_the_policy_file_is_reloaded_and_a_broken_edit_changes_nothing(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(access.PolicyFile, "CHECK_EVERY", 0.0)
    path = tmp_path / "access.toml"
    path.write_text(POLICY)
    events = []
    policy_file = access.PolicyFile(str(path), on_event=lambda action, detail: events.append((action, detail)))
    first = policy_file.current()
    assert not first.can_read(["reader"], "billing-eu") and events == []

    path.write_text(POLICY + '\n[clients."newcomer"]\nread = ["*"]\n')
    second = policy_file.current()
    assert second.can_read(["newcomer"], "anything") and second.digest != first.digest
    assert events == [("policy.loaded", {"sha256": second.digest, "clients": 5})]

    with caplog.at_level(logging.ERROR, logger="langtrail.access"):
        path.write_text('[clients."reader"]\nadmin = "everything"\n')  # a broken edit
        assert policy_file.current() is second and policy_file.current() is second
    assert [action for action, _ in events] == ["policy.loaded", "policy.reload_failed"]  # reported once
    assert events[-1][1]["in_force"] == second.digest and "previous one stays in force" in caplog.text

    path.unlink()  # a deleted file does not open the doors either
    assert policy_file.current() is second
    path.write_text(POLICY)
    assert policy_file.current().digest == first.digest


def test_settings_that_do_not_make_sense_are_refused(tmp_path, pki):
    policy_path = tmp_path / "access.toml"
    policy_path.write_text(POLICY)
    tls = {"tls_cert": pki.path("server.pem"), "tls_key": pki.path("server.key")}
    bad = tmp_path / "bad.toml"
    bad.write_text('[clients."a"]\nraed = ["x"]\n')
    for options, message in [
        ({"access_file": str(policy_path)}, "--access needs --client-ca"),
        ({**tls, "access_file": str(policy_path)}, "--access needs --client-ca"),
        ({**pki.server(), "access_file": str(policy_path), "allow_cns": ["svc-a"]}, "--access and --allow-cn"),
        ({**pki.server(), "access_file": str(tmp_path / "missing.toml")}, "cannot read"),
        ({**pki.server(), "access_file": str(bad)}, "unknown entries: raed"),
    ]:
        with pytest.raises(ValueError, match=message):
            make_collector(tmp_path / "never.db", port=0, **options)
    assert not (tmp_path / "never.db").exists()  # nothing is opened until the settings pass
    args = ["--db", str(tmp_path / "never.db"), "collect", "--port", "0", "--tls-cert", pki.path("server.pem"),
            "--tls-key", pki.path("server.key"), "--client-ca", pki.path("ca.pem"), "--access", str(bad)]
    assert main(args) == 2 and not (tmp_path / "never.db").exists()


def test_a_collector_without_a_policy_keeps_no_audit_log(tmp_path, pki, ledgers):
    with running_collector(tmp_path / "collector.db", **pki.server()) as (_, store, port):
        assert send(sender(ledgers, pki, port, "svc-a"), "checkout", "hello") == 0
        assert https_request(port, pki, client="nobody")[0] == 200  # as before: any certificate from the CA
        assert not audit.exists(store)
    assert main(["--db", str(tmp_path / "collector.db"), "audit", "verify"]) == 2


# ------------------------------------------------------------------- writing
def test_senders_can_write_only_where_the_policy_says(guarded, ledgers, pki, caplog):
    store, port, _ = guarded
    assert send(sender(ledgers, pki, port, "svc-a"), "checkout", "hello", "again") == 0
    assert send(sender(ledgers, pki, port, "svc-b"), "billing-eu", "invoice") == 0
    assert run_names(store, "checkout") == ["handle", "handle", "model.call", "model.call"]
    assert run_names(store, "billing-eu") == ["handle", "model.call"]

    # A sender that names a project it may not write to: every record is refused, one by one.
    wrong = sender(ledgers, pki, port, "svc-b")
    with caplog.at_level(logging.WARNING, logger="langtrail.remote"):
        assert send(wrong, "checkout", "sneaky") == 0  # nothing left waiting: refused records are not retried
    assert run_names(store, "checkout") == ["handle", "handle", "model.call", "model.call"]
    assert "may not write to project 'checkout'" in caplog.text
    assert len(Store(wrong.db_path).query("SELECT 1 FROM runs")) == 4  # all of it is still in the sender's own record
    assert store.query_one("SELECT COUNT(*) AS n FROM projects")["n"] == 2  # and no project was created on the way

    # A reader cannot write at all, and neither can a certificate the policy does not list.
    assert send(sender(ledgers, pki, port, "reader"), "checkout", "read-only") == 0
    assert run_names(store, "checkout") == ["handle", "handle", "model.call", "model.call"]
    unlisted = sender(ledgers, pki, port, "nobody")
    assert send(unlisted, "checkout", "who am i") > 0  # refused as a whole, so it is kept and retried
    assert run_names(store, "checkout") == ["handle", "handle", "model.call", "model.call"]

    batches = audit_rows(store, action="write.batch")
    allowed = [r["actor"] for r in batches if r["outcome"] == "allowed"]  # a sender's records may take several requests
    assert set(allowed) == {"svc-a", "svc-b"} and allowed.index("svc-a") < allowed.index("svc-b")
    stored = {}
    for row in audit_rows(store, action="write.batch", actor="svc-a"):
        for kind, n in row["detail"]["stored"]["checkout"].items():
            stored[kind] = stored.get(kind, 0) + n
    assert stored == {"run_create": 4, "run_update": 4}
    denied = [r for r in batches if r["outcome"] == "denied"]
    assert {r["actor"] for r in denied} == {"svc-b", "reader"} and all(r["detail"]["denied"] for r in denied)
    refused = audit_rows(store, actor="nobody")
    assert refused and all(r["outcome"] == "denied" and r["action"] == "request" for r in refused)


def test_a_sender_cannot_reach_into_another_project(guarded, ledgers, pki):
    """Naming a project you may write to is not enough when the record touches someone else's."""
    store, port, _ = guarded
    victim = sender(ledgers, pki, port, "svc-a")
    assert send(victim, "checkout", "hello") == 0
    target = store.query_one("SELECT * FROM runs WHERE name = 'handle'")
    victim.create_feedback(target["id"], key="helpful", score=1)
    assert victim.flush_remote(10) == 0
    theirs = store.query_one("SELECT * FROM feedback")
    before = [dict(r) for r in store.query("SELECT * FROM runs ORDER BY id")]

    own = run_op("billing-eu")
    status, answer = post(
        port, pki, "svc-b",
        run_op("billing-eu", id=target["id"]),                                          # 0 overwrite a run by its id
        {"kind": "run_update", "row": {"id": target["id"], "outputs": '{"x":"overwritten"}'}},   # 1 change it
        run_op("billing-eu", trace_id=target["trace_id"]),                              # 2 join its trace
        own,                                                                            # 3 fine: its own run
        {"kind": "run_update", "row": {"id": own["row"]["id"], "trace_id": target["trace_id"]}},  # 4 move own run in
        {"kind": "feedback", "row": {"id": str(uuid.uuid4()), "key": "bad", "run_id": target["id"], "score": 0}},  # 5
        {"kind": "feedback", "row": {"id": str(uuid.uuid4()), "key": "bad", "score": 0}, "project": "checkout"},   # 6
        {"kind": "feedback", "row": {"id": theirs["id"], "key": "helpful", "run_id": own["row"]["id"], "score": 0}},  # 7 replace theirs
        {"kind": "feedback", "row": {"id": str(uuid.uuid4()), "key": "k", "run_id": str(uuid.uuid4())}},           # 8 no such run
        {"kind": "feedback", "row": {"id": str(uuid.uuid4()), "key": "k"}},                                        # 9 attached to nothing
        {"kind": "run_update", "row": {"id": own["row"]["id"], "outputs": "{}", "end_time": "2026-01-01T00:00:01+00:00"}},  # 10 fine
        {"kind": "feedback", "row": {"id": str(uuid.uuid4()), "key": "mine", "run_id": own["row"]["id"], "score": 1}},      # 11 fine
        run_op("checkout"),                                                             # 12 the plain case
    )
    assert status == 200
    assert [r["index"] for r in answer["rejected"]] == [0, 1, 2, 4, 5, 6, 7, 8, 9, 12] and answer["accepted"] == 3
    assert all(r["error"].startswith("not allowed: ") for r in answer["rejected"])

    assert [dict(r) for r in store.query("SELECT * FROM runs WHERE project_id = ? ORDER BY id", (target["project_id"],))] == before
    assert dict(store.query_one("SELECT * FROM feedback WHERE id = ?", (theirs["id"],))) == dict(theirs)
    assert [f["key"] for f in store.query("SELECT key FROM feedback ORDER BY key")] == ["helpful", "mine"]
    mine = store.query_one("SELECT * FROM runs WHERE id = ?", (own["row"]["id"],))
    assert mine["trace_id"] == own["row"]["trace_id"] and mine["end_time"]  # not moved; its own update applied

    entry = audit_rows(store, action="write.batch", actor="svc-b")[-1]
    assert entry["outcome"] == "partial"
    assert entry["detail"]["stored"] == {"billing-eu": {"run_create": 1, "run_update": 1, "feedback": 1}}
    assert sum(entry["detail"]["denied"].values()) == 10

    # An administrator may do all of it.
    status, answer = post(port, pki, "admin", {"kind": "run_update", "row": {"id": target["id"], "tags": '["reviewed"]'}})
    assert status == 200 and answer == {"accepted": 1, "rejected": []}
    assert store.query_one("SELECT tags FROM runs WHERE id = ?", (target["id"],))["tags"] == '["reviewed"]'


def test_invalid_and_denied_records_are_told_apart(guarded, pki):
    store, port, _ = guarded
    status, answer = post(port, pki, "svc-a", run_op("checkout"), run_op("checkout", id="not-a-uuid"), run_op("billing-eu"))
    assert status == 200 and answer["accepted"] == 1
    assert answer["rejected"][0]["error"] == "row.id is not a UUID"
    assert answer["rejected"][1]["error"].startswith("not allowed: ")
    entry = audit_rows(store, action="write.batch")[-1]
    assert entry["outcome"] == "partial" and entry["detail"]["invalid"] == 1 and entry["detail"]["denied"] == {"billing-eu": 1}
    # A refused record leaves nothing behind, not even the project it named.
    assert post(port, pki, "svc-a", run_op("made-up-project"))[1]["accepted"] == 0
    assert [p["name"] for p in store.query("SELECT name FROM projects")] == ["checkout"]
    # A request in which no record is even valid is "refused", not "allowed".
    assert post(port, pki, "svc-a", run_op("checkout", id="not-a-uuid"))[1]["accepted"] == 0
    entry = audit_rows(store, action="write.batch")[-1]
    assert entry["outcome"] == "refused" and entry["detail"] == {"invalid": 1}
    # A request that is refused before any record is looked at is in the log too.
    status, _ = https_request(port, pki, client="svc-a", path=wire.BATCH_PATH, body=b"{not json")
    assert status == 400
    entry = audit_rows(store, action="write.batch")[-1]
    assert entry["outcome"] == "refused" and "not valid JSON" in entry["detail"]["reason"]


# ------------------------------------------------------------------- reading
def test_readers_see_only_their_projects(guarded, ledgers, pki):
    store, port, _ = guarded
    assert send(sender(ledgers, pki, port, "svc-a"), "checkout", "hello") == 0
    assert send(sender(ledgers, pki, port, "svc-b"), "billing-eu", "invoice") == 0
    trace = {p: store.query_one(
        "SELECT r.trace_id FROM runs r JOIN projects p ON p.id = r.project_id WHERE p.name = ?", (p,))["trace_id"]
        for p in ("checkout", "billing-eu")}

    def get(client, path):
        return https_request(port, pki, client=client, path=path)

    # The reader of checkout: its project, its trace, and nothing that says another project exists.
    status, page = get("reader", "/")
    assert status == 200 and "checkout" in page and "billing-eu" not in page
    assert "the projects above" in page and "Audit log" not in page
    assert get("reader", "/projects/checkout")[0] == 200
    status, page = get("reader", f"/traces/{trace['checkout']}")
    assert status == 200 and "HELLO" in page
    assert get("reader", f"/export/{trace['checkout']}")[0] == 200
    for hidden in ("/projects/billing-eu", f"/traces/{trace['billing-eu']}", f"/export/{trace['billing-eu']}",
                   "/assessments/billing-eu", "/audit", "/datasets"):
        status, page = get("reader", hidden)
        # Exactly what a path that does not exist gets, so the answer says nothing about what is there.
        assert (status, page) == (404, render.page_not_found(hidden)), hidden
    assert get("reader", "/projects/no-such-project") == (404, render.page_not_found("/projects/no-such-project"))

    # svc-b reads billing-*; svc-a may only write, so it is shown an empty list.
    status, page = get("svc-b", "/")
    assert "billing-eu" in page and "checkout" not in page
    assert get("svc-b", f"/traces/{trace['billing-eu']}")[0] == 200
    assert get("svc-b", f"/traces/{trace['checkout']}")[0] == 404
    status, page = get("svc-a", "/")
    assert status == 200 and "checkout" not in page and "No projects yet" in page
    assert get("svc-a", "/projects/checkout")[0] == 404

    # The administrator sees everything, the audit log included.
    status, page = get("admin", "/")
    assert "checkout" in page and "billing-eu" in page and '<a href="/audit">Audit log</a>' in page
    assert get("admin", f"/traces/{trace['billing-eu']}")[0] == 200 and get("admin", "/datasets")[0] == 200
    status, page = get("admin", "/audit?actor=reader&outcome=denied")
    assert status == 200 and "read.project" in page and "billing-eu" in page and "Head of the chain" in page
    assert "http://" not in page and "https://" not in page

    # What a caller typed into the address bar ends up in the log, so the audit page escapes it like any stored value.
    assert get("reader", "/projects/%3Cscript%3Ealert(1)%3C%2Fscript%3E")[0] == 404
    page = get("admin", "/audit")[1]
    assert "<script>alert(1)" not in page and "&lt;script&gt;alert(1)" in page

    # A certificate the policy does not list gets one answer to everything.
    for path in ("/", "/projects/checkout", wire.HEALTH_PATH, "/audit"):
        status, text = get("nobody", path)
        assert status == 403 and "no entry in the collector's access policy" in text

    reads = [(r["actor"], r["action"], r["target"], r["outcome"]) for r in audit_rows(store) if r["action"].startswith(("read.", "export.", "request"))]
    assert ("reader", "read.projects", None, "allowed") in reads
    assert ("reader", "read.trace", trace["checkout"], "allowed") in reads
    assert ("reader", "export.trace", trace["checkout"], "allowed") in reads
    assert ("reader", "read.project", "billing-eu", "denied") in reads
    assert ("reader", "read.trace", trace["billing-eu"], "denied") in reads
    assert ("reader", "read.audit", None, "denied") in reads
    assert ("reader", "read.project", "no-such-project", "denied") in reads
    assert ("svc-b", "read.trace", trace["checkout"], "denied") in reads
    assert ("admin", "read.audit", None, "allowed") in reads
    assert ("nobody", "request", "/projects/checkout", "denied") in reads
    allowed_trace = next(r for r in audit_rows(store, action="read.trace", outcome="allowed"))
    assert allowed_trace["detail"] == {"projects": ["checkout"]} and allowed_trace["address"] == "127.0.0.1"


def test_a_trace_that_spans_projects_needs_every_one_of_them(guarded, pki):
    store, port, _ = guarded
    root = run_op("checkout")
    child = run_op("billing-eu", trace_id=root["row"]["trace_id"], parent_id=root["row"]["id"])
    assert post(port, pki, "admin", root, child)[1]["accepted"] == 2  # only someone who may write both can make one
    path = f"/traces/{root['row']['trace_id']}"
    assert https_request(port, pki, client="reader", path=path)[0] == 404
    assert https_request(port, pki, client="svc-b", path=path)[0] == 404
    assert https_request(port, pki, client="admin", path=path)[0] == 200
    assert audit_rows(store, action="read.trace", actor="admin")[-1]["detail"] == {"projects": ["billing-eu", "checkout"]}


def test_the_call_map_and_component_pages_follow_the_project(guarded, ledgers, pki):
    store, port, _ = guarded
    assert send(sender(ledgers, pki, port, "svc-a"), "checkout", "hello") == 0
    assert send(sender(ledgers, pki, port, "svc-b"), "billing-eu", "invoice") == 0

    def get(client, path):
        return https_request(port, pki, client=client, path=path)

    status, page = get("reader", "/projects/checkout/map")
    assert status == 200 and "checkout: call map" in page and "model.call" in page
    status, page = get("reader", "/projects/checkout/components/handle")
    assert status == 200 and "What went in" in page and "hello" in page
    assert '<a href="/projects/checkout/map">call map</a>' in get("reader", "/projects/checkout")[1]
    for hidden in ("/projects/billing-eu/map", "/projects/billing-eu/components/handle",
                   "/projects/no-such-project/map", "/projects/no-such-project/components/handle"):
        assert get("reader", hidden) == (404, render.page_not_found(hidden)), hidden
    assert get("svc-a", "/projects/checkout/map")[0] == 404  # may write there, may not read
    assert get("admin", "/projects/billing-eu/components/handle")[0] == 200
    assert get("reader", "/projects/checkout/components/no-such-component")[0] == 404

    reads = [(r["actor"], r["action"], r["target"], r["outcome"]) for r in audit_rows(store) if r["action"] in ("read.map", "read.component")]
    assert reads == [
        ("reader", "read.map", "checkout", "allowed"),
        ("reader", "read.component", "checkout", "allowed"),  # the project, never the component's name
        ("reader", "read.map", "billing-eu", "denied"),
        ("reader", "read.component", "billing-eu", "denied"),
        ("reader", "read.map", "no-such-project", "denied"),
        ("reader", "read.component", "no-such-project", "denied"),
        ("svc-a", "read.map", "checkout", "denied"),
        ("admin", "read.component", "billing-eu", "allowed"),
        ("reader", "read.component", "checkout", "not_found"),
    ]
    assert "handle" not in json.dumps([dict(r) for r in store.query("SELECT * FROM audit")])


def test_a_component_page_does_not_name_callers_in_other_projects(guarded, pki):
    store, port, _ = guarded
    root = run_op("checkout", name="confidential-caller")
    child = run_op("billing-eu", name="billing-step", trace_id=root["row"]["trace_id"], parent_id=root["row"]["id"])
    assert post(port, pki, "admin", root, child)[1]["accepted"] == 2
    status, page = https_request(port, pki, client="svc-b", path="/projects/billing-eu/components/billing-step")
    assert status == 200 and "entry point" in page and "confidential-caller" not in page
    status, page = https_request(port, pki, client="svc-b", path="/projects/billing-eu/map")
    assert status == 200 and "billing-step" in page and "confidential-caller" not in page
    status, page = https_request(port, pki, client="admin", path="/projects/checkout/map")
    assert status == 200 and "confidential-caller" in page and "billing-step" not in page  # each map is one project's


def test_the_usage_table_counts_only_visible_projects(guarded, ledgers, pki):
    store, port, _ = guarded
    assert send(sender(ledgers, pki, port, "svc-b"), "billing-eu", "invoice") == 0
    status, page = https_request(port, pki, client="reader", path="/")
    assert status == 200 and "secret-model" not in page  # a model used only in a project the reader cannot see
    assert "secret-model" in https_request(port, pki, client="svc-b", path="/")[1]


def test_health_tells_a_client_what_it_may_do(guarded, ledgers, pki, capsys):
    store, port, _ = guarded
    status, text = https_request(port, pki, client="svc-b", path=wire.HEALTH_PATH)
    assert status == 200 and json.loads(text)["access"] == {"read": ["billing-*"], "write": ["billing-*"], "admin": False}
    ledger = sender(ledgers, pki, port, "svc-a")
    send(ledger, "checkout", "hello")
    common = ["--db", str(ledger.db_path), "push", "--endpoint", f"https://localhost:{port}", "--ca-file", pki.path("ca.pem")]
    assert main(common + ["--client-cert", pki.path("svc-a.pem"), "--client-key", pki.path("svc-a.key"), "--check"]) == 0
    out = capsys.readouterr().out
    assert "lets this client write to: checkout" in out and "and read from: nothing" in out
    assert main(common + ["--client-cert", pki.path("admin.pem"), "--client-key", pki.path("admin.key"), "--check"]) == 0
    assert "makes this client an administrator" in capsys.readouterr().out
    assert main(common + ["--client-cert", pki.path("nobody.pem"), "--client-key", pki.path("nobody.key"), "--check"]) == 2
    assert "403" in capsys.readouterr().err
    assert [r["actor"] for r in audit_rows(store, action="check.health")] == ["svc-b", "svc-a", "admin"]


def test_a_changed_policy_takes_effect_without_a_restart(guarded, ledgers, pki, monkeypatch):
    monkeypatch.setattr(access.PolicyFile, "CHECK_EVERY", 0.0)
    store, port, policy_path = guarded
    assert send(sender(ledgers, pki, port, "svc-b"), "billing-eu", "invoice") == 0
    assert https_request(port, pki, client="reader", path="/projects/billing-eu")[0] == 404
    policy_path.write_text(POLICY.replace('read = ["checkout"]', 'read = ["checkout", "billing-*"]'))
    assert https_request(port, pki, client="reader", path="/projects/billing-eu")[0] == 200
    policy_path.write_text("this is not a policy")
    assert https_request(port, pki, client="reader", path="/projects/billing-eu")[0] == 200  # the last good one holds
    assert https_request(port, pki, client="nobody", path="/")[0] == 403
    events = [r["action"] for r in audit_rows(store) if r["action"].startswith(("policy.", "collector."))]
    assert events == ["collector.started", "policy.loaded", "policy.reload_failed"]
    loaded = audit_rows(store, action="policy.loaded")[0]
    assert loaded["detail"]["clients"] == 4 and len(loaded["detail"]["sha256"]) == 64 and loaded["actor"] is None


# ------------------------------------------------------------- the audit log
def test_the_audit_log_never_holds_record_content(guarded, ledgers, pki):
    store, port, _ = guarded
    assert send(sender(ledgers, pki, port, "svc-a"), "checkout", "a very private question") == 0
    trace_id = store.query_one("SELECT trace_id FROM runs")["trace_id"]
    https_request(port, pki, client="reader", path=f"/traces/{trace_id}")
    https_request(port, pki, client="reader", path="/projects/checkout?q=private")
    everything = json.dumps([dict(r) for r in store.query("SELECT * FROM audit")])
    assert "private" not in everything.lower() and "secret-model" not in everything
    first = audit_rows(store)[0]
    assert first["seq"] == 1 and first["action"] == "collector.started" and first["prev_hash"] == audit.GENESIS
    assert first["detail"]["policy_sha256"] == access.Policy.parse(POLICY.encode()).digest


def test_refused_connections_are_logged_but_cannot_flood_the_log(guarded, pki):
    store, port, _ = guarded
    for _ in range(5):
        with pytest.raises((ssl.SSLError, OSError)):
            https_request(port, pki, client=None)  # no certificate at all
    assert wait_for(lambda: audit_rows(store, action="tls.refused"))
    refused = audit_rows(store, action="tls.refused")
    assert len(refused) == 1  # five attempts, one entry
    assert refused[0]["actor"] is None and refused[0]["address"] == "127.0.0.1" and refused[0]["outcome"] == "refused"
    assert refused[0]["detail"]["reason"]


def test_refused_connections_are_counted_between_entries(tmp_path, pki, monkeypatch):
    policy_path = tmp_path / "access.toml"
    policy_path.write_text(POLICY)
    with running_collector(tmp_path / "collector.db", **pki.server(access_file=str(policy_path))) as (server, store, port):
        for _ in range(3):
            with pytest.raises((ssl.SSLError, OSError)):
                https_request(port, pki, client=None)
        assert wait_for(lambda: server._refused.get("127.0.0.1", [0, 0])[1] == 2)
        server.REFUSED_EVERY = 0.0
        with pytest.raises((ssl.SSLError, OSError)):
            https_request(port, pki, client=None)
        assert wait_for(lambda: len(audit_rows(store, action="tls.refused")) == 2)
        assert audit_rows(store, action="tls.refused")[1]["detail"]["earlier_attempts_not_listed"] == 2


def test_nothing_is_stored_or_shown_if_the_audit_entry_cannot_be_written(guarded, ledgers, pki, monkeypatch):
    store, port, _ = guarded
    ledger = sender(ledgers, pki, port, "svc-a")
    assert send(ledger, "checkout", "before") == 0
    count = len(audit_rows(store))

    def broken(*args, **kwargs):
        raise sqlite3.OperationalError("disk full")

    monkeypatch.setattr(audit, "append", broken)
    assert send(ledger, "checkout", "during") > 0  # the collector answers 500; the sender keeps its records
    assert len(store.query("SELECT 1 FROM runs")) == 2
    status, page = https_request(port, pki, client="reader", path="/projects/checkout")
    assert status == 500 and "handle" not in page  # no entry, no page
    monkeypatch.undo()
    assert ledger.flush_remote(10) == 0 and len(store.query("SELECT 1 FROM runs")) == 4
    assert len(audit_rows(store)) == count + 1 and audit.verify(store).ok


def tampered(store, sql, params=()):
    conn = sqlite3.connect(store.path)
    conn.execute(sql, params)
    conn.commit()
    conn.close()


def test_verify_finds_changes_removals_and_reordering(guarded, ledgers, pki, capsys, tmp_path):
    store, port, _ = guarded
    assert send(sender(ledgers, pki, port, "svc-a"), "checkout", "hello") == 0
    for path in ("/", "/projects/checkout", "/projects/billing-eu", "/audit"):
        https_request(port, pki, client="reader", path=path)
    db = ["--db", str(store.path), "audit"]

    good = audit.verify(store)
    assert good.ok and good.entries == len(audit_rows(store)) >= 6 and good.head == audit.head(store)
    assert main(db + ["verify"]) == 0
    out = capsys.readouterr().out
    assert "chain intact" in out and f"head: {good.head[0]}:{good.head[1]}" in out
    noted = f"{good.head[0]}:{good.head[1]}"
    assert main(db + ["verify", "--expect", noted]) == 0
    capsys.readouterr()

    assert main(db + ["show", "--actor", "reader", "--outcome", "denied"]) == 0
    shown = capsys.readouterr().out.strip().splitlines()
    assert len(shown) == 2 and "read.project" in shown[0] and "billing-eu" in shown[0] and "read.audit" in shown[1]
    assert main(db + ["show", "--json", "--limit", "3"]) == 0
    lines = [json.loads(line) for line in capsys.readouterr().out.strip().splitlines()]
    assert [r["seq"] for r in lines] == [good.head[0] - 2, good.head[0] - 1, good.head[0]]

    original = [dict(r) for r in store.query("SELECT * FROM audit ORDER BY seq")]

    def restore():
        tampered(store, "DELETE FROM audit")
        for r in original:
            tampered(store, "INSERT INTO audit VALUES (?,?,?,?,?,?,?,?,?,?)", tuple(r.values()))
        assert audit.verify(store).ok

    # 1. An entry is edited: a denial turned into something innocent.
    denial = audit_rows(store, action="read.project", outcome="denied")[0]["seq"]
    tampered(store, "UPDATE audit SET outcome = 'allowed' WHERE seq = ?", (denial,))
    result = audit.verify(store)
    assert not result.ok and result.problem == f"entry {denial} was changed after it was written"
    assert result.head[0] == denial - 1 and result.entries == denial - 1
    assert main(db + ["verify"]) == 1 and f"AUDIT LOG NOT INTACT: entry {denial} was changed" in capsys.readouterr().err
    restore()

    # 2. An entry is removed from the middle.
    tampered(store, "DELETE FROM audit WHERE seq = 3")
    assert audit.verify(store).problem == "entry 3 is missing"
    restore()
    tampered(store, "DELETE FROM audit WHERE seq IN (2, 3, 4)")
    assert audit.verify(store).problem == "entries 2 to 4 are missing"
    restore()

    # 3. An entry is edited and its own hash recomputed, but not the ones after it.
    row = original[3]
    forged = audit.entry_hash(row["prev_hash"], row["seq"], row["at"], "someone-else", row["address"], row["action"],
                              row["target"], row["outcome"], row["detail"])
    tampered(store, "UPDATE audit SET actor = 'someone-else', hash = ? WHERE seq = ?", (forged, row["seq"]))
    assert audit.verify(store).problem == f"entry {row['seq'] + 1} does not follow entry {row['seq']}: one of them was replaced"
    restore()

    # 4. Two entries swap places.
    a, b = original[2], original[3]
    tampered(store, "DELETE FROM audit WHERE seq IN (?, ?)", (a["seq"], b["seq"]))
    for seq, r in ((a["seq"], b), (b["seq"], a)):
        tampered(store, "INSERT INTO audit VALUES (?,?,?,?,?,?,?,?,?,?)", (seq, *list(r.values())[1:]))
    assert not audit.verify(store).ok
    restore()

    # 5. The end is cut off. The chain that is left is intact, so only the noted head gives it away.
    tampered(store, "DELETE FROM audit WHERE seq > ?", (good.head[0] - 2,))
    assert audit.verify(store).ok
    cut = audit.verify(store, (good.head[0], good.head[1]))
    assert not cut.ok and cut.problem == f"entry {good.head[0]} is gone: the log was cut back since it was noted"
    assert main(db + ["verify", "--expect", noted]) == 1
    capsys.readouterr()
    restore()

    # 6. Someone with the database rewrites an entry and every hash after it. Again only the noted head catches it.
    prev = original[1]["hash"]
    for r in original[2:]:
        actor = "someone-else" if r["seq"] == 3 else r["actor"]
        digest = audit.entry_hash(prev, r["seq"], r["at"], actor, r["address"], r["action"], r["target"], r["outcome"], r["detail"])
        tampered(store, "UPDATE audit SET actor = ?, prev_hash = ?, hash = ? WHERE seq = ?", (actor, prev, digest, r["seq"]))
        prev = digest
    assert audit.verify(store).ok  # by itself the chain cannot tell
    rewritten = audit.verify(store, (good.head[0], good.head[1]))
    assert not rewritten.ok and "does not have the hash that was noted" in rewritten.problem
    restore()

    assert main(db + ["verify", "--expect", "nonsense"]) == 2
    assert main(["--db", str(tmp_path / "missing.db"), "audit", "verify"]) == 2


def test_concurrent_requests_keep_one_unbroken_chain(guarded, ledgers, pki):
    import threading

    store, port, _ = guarded
    writers = [sender(ledgers, pki, port, "svc-a") for _ in range(1)]
    errors = []

    def read(n):
        try:
            for _ in range(n):
                assert https_request(port, pki, client="reader", path="/")[0] == 200
                assert https_request(port, pki, client="reader", path="/projects/billing-eu")[0] == 404
        except Exception as exc:  # pragma: no cover - reported below
            errors.append(exc)

    def write(ledger, n):
        try:
            for i in range(n):
                assert send(ledger, "checkout", f"q{i}") == 0
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=read, args=(15,)) for _ in range(4)]
    threads += [threading.Thread(target=write, args=(w, 15)) for w in writers]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert not errors
    result = audit.verify(store)
    assert result.ok and result.entries >= 1 + 4 * 30 + 15
    assert len(store.query("SELECT 1 FROM runs")) == 30


def test_the_collector_command_with_a_policy(tmp_path, pki):
    """``langtrail collect --access`` as a real process: the banner, the audit log, a clean stop on SIGTERM."""
    policy_path = tmp_path / "access.toml"
    policy_path.write_text(POLICY)
    port = free_port()
    db = tmp_path / "collector.db"
    env = {k: v for k, v in os.environ.items() if not k.startswith("LANGTRAIL_")}
    command = [sys.executable, "-m", "langtrail.cli", "--db", str(db), "collect", "--port", str(port),
               "--tls-cert", pki.path("server.pem"), "--tls-key", pki.path("server.key"),
               "--client-ca", pki.path("ca.pem"), "--access", str(policy_path)]
    process = subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        def up():
            try:
                return https_request(port, pki, client="reader", path=wire.HEALTH_PATH)[0] == 200
            except OSError:
                return False

        assert wait_for(up, timeout=15)
        ledger = Ledger(db_path=tmp_path / "app.db", endpoint=f"https://localhost:{port}", **pki.client("svc-a"))
        assert send(ledger, "checkout", "hello") == 0
        ledger.cleanup()
        assert https_request(port, pki, client="reader", path="/projects/checkout")[0] == 200
    finally:
        process.send_signal(signal.SIGTERM)
        out, err = process.communicate(timeout=10)
    assert process.returncode == 0
    assert "each limited to what" in out and "(4 certificates listed)" in out
    assert "audit log: on; head of the chain is entry 1, hash " in out
    store = Store(db)
    actions = [r["action"] for r in audit_rows(store)]
    assert actions[0] == "collector.started" and actions[-1] == "collector.stopped"
    assert "write.batch" in actions and "read.project" in actions and audit.verify(store).ok
    assert main(["--db", str(db), "audit", "verify"]) == 0

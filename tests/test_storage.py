# Copyright 2026 Chris Lindeman
# SPDX-License-Identifier: Apache-2.0

import datetime as dt
import json
import os
import sqlite3
import stat
import uuid
from pathlib import Path

import pytest

from langtrail import Attachment, Ledger, RunNode, record
from langtrail.store import Store
from tests.helpers import all_runs, by_name


def test_create_then_update_is_one_row(tmp_path):
    c = Ledger(db_path=tmp_path / "x.db")
    rid = uuid.uuid4()
    c.create_run("r", {"q": 1}, "chain", id=rid, project="p")
    c.update_run(rid, outputs={"a": 2}, end_time=dt.datetime.now(dt.timezone.utc))
    c.flush()
    rows = c.store.query("SELECT * FROM runs")
    assert len(rows) == 1
    run = c.read_run(rid)
    assert run.inputs == {"q": 1} and run.outputs == {"a": 2} and run.end_time is not None
    assert run.project == "p" and run.trace_id == rid and run.order_key


def test_repeated_create_upserts_without_losing_fields(tmp_path):
    c = Ledger(db_path=tmp_path / "x.db")
    rid = uuid.uuid4()
    c.create_run("r", {"q": 1}, "chain", id=rid)
    c.create_run("r", {"q": 1}, "chain", id=rid, outputs={"done": True})
    c.flush()
    assert c.read_run(rid).outputs == {"done": True}
    assert c.store.query_one("SELECT COUNT(*) AS n FROM runs")["n"] == 1


def test_update_without_create_is_dropped(tmp_path):
    c = Ledger(db_path=tmp_path / "x.db")
    c.update_run(uuid.uuid4(), outputs={"orphan": True})
    c.flush()
    assert c.store.query("SELECT * FROM runs") == []


def test_wal_mode_and_flush(tmp_path):
    c = Ledger(db_path=tmp_path / "x.db")
    for i in range(250):
        c.create_run(f"r{i}", {}, "chain")
    c.flush()
    assert c.store.query_one("PRAGMA journal_mode")["journal_mode"] == "wal"
    # A separate connection sees everything after flush().
    other = sqlite3.connect(tmp_path / "x.db")
    assert other.execute("SELECT COUNT(*) FROM runs").fetchone()[0] == 250


def test_cleanup_then_synchronous_writes(tmp_path):
    c = Ledger(db_path=tmp_path / "x.db")
    c.create_run("a", {}, "chain")
    c.cleanup()
    c.create_run("b", {}, "chain")
    assert {r.name for r in c.list_runs()} == {"a", "b"}


def test_hide_inputs_and_outputs(tmp_path, monkeypatch):
    c = Ledger(db_path=tmp_path / "x.db", hide_inputs=True, hide_outputs=lambda o: {"redacted": sorted(o)})

    @record(ledger=c)
    def secret(password):
        return {"token": "abc"}

    secret("hunter2")
    c.flush()
    run = list(c.list_runs())[0]
    assert run.inputs == {}
    assert run.outputs == {"redacted": ["token"]}
    raw = (tmp_path / "x.db").read_bytes()
    assert b"hunter2" not in raw


def test_hide_inputs_env(ledger, monkeypatch, tmp_path):
    monkeypatch.setenv("LANGTRAIL_HIDE_INPUTS", "true")
    c = Ledger(db_path=tmp_path / "env.db")
    c.create_run("r", {"secret": 1}, "chain")
    c.flush()
    assert list(c.list_runs())[0].inputs == {}


def test_failing_hide_callable_fails_closed(tmp_path):
    c = Ledger(db_path=tmp_path / "x.db", hide_inputs=lambda d: 1 / 0)
    c.create_run("r", {"secret": 1}, "chain")
    c.flush()
    assert list(c.list_runs())[0].inputs == {}


def test_runtime_block_does_not_copy_env(ledger, monkeypatch):
    monkeypatch.setenv("EXAMPLE_SERVICE_API_KEY", "sk-should-not-appear")
    monkeypatch.setenv("LANGTRAIL_PROJECT", "proj")

    @record
    def fn():
        return 1

    fn()
    run = by_name(ledger, "fn")
    runtime = run.extra["runtime"]
    assert runtime["sdk"] == "langtrail" and "runtime_version" in runtime
    blob = json.dumps(run.extra)
    assert "sk-should-not-appear" not in blob and "EXAMPLE_SERVICE" not in blob
    assert run.project == "proj"


def test_serialization_of_odd_types(ledger):
    class Thing:
        def __str__(self):
            return "thing!"

    @record
    def fn(data):
        return {"ok": True}

    fn({"b": b"\x00\x01", "when": dt.datetime(2024, 1, 1), "s": {1}, "u": uuid.UUID(int=1), "t": Thing(), 3: "int-key"})
    run = by_name(ledger, "fn")
    assert run.inputs["data"] == {
        "b": "AAE=",
        "when": "2024-01-01T00:00:00",
        "s": [1],
        "u": str(uuid.UUID(int=1)),
        "t": "thing!",
        "3": "int-key",
    }


def test_attachments(ledger, tmp_path):
    f = tmp_path / "note.txt"
    f.write_text("from disk")

    @record
    def with_file(doc: Attachment, other: Attachment):
        return 1

    with_file(Attachment("text/plain", b"hello"), ("text/plain", Path(f)))
    run = by_name(ledger, "with_file")
    assert run.inputs == {}
    assert ledger.read_attachment(run.id, "doc") == Attachment("text/plain", b"hello")
    with pytest.raises(LookupError):  # Path attachments need allow_file_attachments
        ledger.read_attachment(run.id, "other")

    @record(allow_file_attachments=True)
    def allowed(doc: Attachment):
        return 1

    allowed(("text/plain", Path(f)))
    assert ledger.read_attachment(by_name(ledger, "allowed").id, "doc").data == b"from disk"


def test_feedback_crud(ledger):
    run = RunNode(name="r")
    run.start_record()
    run.finish_record()
    fb = ledger.create_feedback(run.id, "quality", score=0.123456, comment="ok")
    ledger.create_feedback(run.id, "label", value="good", source_type="model")
    items = list(ledger.list_feedback(run_ids=[run.id]))
    assert {f.key for f in items} == {"quality", "label"}
    assert ledger.read_feedback(fb.id).score == 0.1235
    assert [f.key for f in ledger.list_feedback(feedback_key="label")] == ["label"]
    ledger.delete_feedback(fb.id)
    assert [f.key for f in ledger.list_feedback(run_ids=[run.id])] == ["label"]
    with pytest.raises(ValueError):
        ledger.create_feedback(run.id, "x", project_id=uuid.uuid4())
    with pytest.raises(TypeError):
        ledger.create_feedback(run.id, "x", score="1")


def test_datasets_and_examples(ledger):
    ds = ledger.create_dataset("qa", description="questions")
    with pytest.raises(ValueError):
        ledger.create_dataset("qa")
    ex = ledger.create_example({"q": "1+1"}, dataset_id=ds.id, outputs={"a": "2"}, split="train")
    ledger.create_examples(inputs=[{"q": "2+2"}, {"q": "3+3"}], outputs=[{"a": "4"}, {"a": "6"}], dataset_name="qa")
    examples = list(ledger.list_examples(dataset_name="qa"))
    assert [e.inputs["q"] for e in examples] == ["1+1", "2+2", "3+3"]
    assert [e.id for e in ledger.list_examples(dataset_id=ds.id, splits=["train"])] == [ex.id]
    updated = ledger.update_example(ex.id, outputs={"a": "two"})
    assert updated.outputs == {"a": "two"} and updated.modified_at >= ex.modified_at
    assert ledger.read_dataset("qa").example_count == 3
    ledger.delete_example(ex.id)
    assert len(list(ledger.list_examples(dataset_id=ds.id))) == 2
    assert [d.name for d in ledger.list_datasets()] == ["qa"]
    ledger.delete_dataset(dataset_name="qa")
    assert not ledger.has_dataset("qa")


def test_projects(ledger):
    p = ledger.create_project("exp", metadata={"a": 1})
    ledger.update_project(p.id, metadata={"b": 2})
    assert ledger.read_project("exp").metadata == {"a": 1, "b": 2}
    assert ledger.has_project("exp")
    ledger.delete_project(name="exp")
    assert not ledger.has_project("exp")


def test_prune_deletes_old_traces_only(ledger):
    old = RunNode(name="old", start_time=dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=40))
    old.start_record()
    child = old.child("old-child", start_time=old.start_time)
    child.start_record()
    child.end(end_time=old.start_time + dt.timedelta(seconds=1))
    child.finish_record()
    old.end(end_time=old.start_time + dt.timedelta(seconds=2))
    old.finish_record()
    ledger.create_feedback(old.id, "k", score=1)

    @record
    def recent():
        return 1

    recent()
    result = ledger.prune(30)
    assert result == {"traces": 1, "runs": 2}
    assert [r.name for r in all_runs(ledger)] == ["recent"]
    assert list(ledger.list_feedback()) == []


def test_import_sets_litellm_local_cost_map():
    import subprocess, sys
    code = "import os; os.environ.pop('LITELLM_LOCAL_MODEL_COST_MAP', None); import langtrail; print(os.environ['LITELLM_LOCAL_MODEL_COST_MAP'])"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "True"


def test_import_keeps_user_litellm_setting():
    import os, subprocess, sys
    env = {**os.environ, "LITELLM_LOCAL_MODEL_COST_MAP": "False"}
    code = "import os, langtrail; print(os.environ['LITELLM_LOCAL_MODEL_COST_MAP'])"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, env=env)
    assert out.stdout.strip() == "False"


posix_only = pytest.mark.skipif(os.name != "posix", reason="POSIX file permissions")


def _mode(path) -> int:
    return stat.S_IMODE(os.stat(path).st_mode)


@pytest.fixture
def open_umask():
    """The usual default: a new file is readable by every account on the host."""
    previous = os.umask(0o022)
    yield
    os.umask(previous)


@posix_only
def test_a_new_database_and_its_side_files_are_for_the_owner_only(tmp_path, open_umask):
    path = tmp_path / "x.db"
    ledger = Ledger(db_path=path)
    ledger.create_run("r", {"q": "the newest record"}, "chain", project="p")
    ledger.flush()
    # While the database is open, the newest records are in the -wal file, in full.
    assert b"the newest record" in Path(f"{path}-wal").read_bytes()
    for suffix in ("", "-wal", "-shm"):
        assert _mode(f"{path}{suffix}") == 0o600, suffix or "database"


@posix_only
def test_side_files_an_older_version_left_readable_are_closed_on_open(tmp_path, open_umask):
    path = tmp_path / "x.db"
    # What versions up to 0.2.0 did: let SQLite create everything, then tighten the database alone.
    old = sqlite3.connect(path)
    old.execute("PRAGMA journal_mode=WAL")
    old.execute("CREATE TABLE t (x)")
    os.chmod(path, 0o600)
    assert _mode(f"{path}-wal") == 0o644 and _mode(f"{path}-shm") == 0o644
    try:
        Store(path).query("SELECT 1")
        assert _mode(f"{path}-wal") == 0o600 and _mode(f"{path}-shm") == 0o600
    finally:
        old.close()


@posix_only
def test_side_files_only_ever_lose_access(tmp_path, open_umask):
    path = tmp_path / "x.db"
    old = sqlite3.connect(path)
    old.execute("PRAGMA journal_mode=WAL")
    old.execute("CREATE TABLE t (x)")
    try:
        os.chmod(path, 0o640)  # the owner shares the database with a group
        os.chmod(f"{path}-shm", 0o600)
        Store(path).query("SELECT 1")
        assert _mode(path) == 0o640  # an existing database keeps the permissions it was given
        assert _mode(f"{path}-wal") == 0o640  # was 0644: nothing beyond what the database allows
        assert _mode(f"{path}-shm") == 0o600  # was already narrower: left alone
    finally:
        old.close()

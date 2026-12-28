# Copyright 2026 Chris Lindeman
# SPDX-License-Identifier: Apache-2.0

import http.client
import json
import logging
import os
import socket
import stat
import subprocess
import sys
import threading

import pytest

from langtrail import RunNode, record, step
from langtrail.cli import main
from langtrail.viewer import render
from langtrail.viewer.server import make_server
from tests.helpers import all_runs, by_name

XSS = '<script>alert("x")</script>'


def seed(ledger):
    @record(name=XSS, tags=[XSS], metadata={"note": XSS, "provider": "ollama", "model": "llama3.2"}, kind="llm")
    def evil(text):
        return {"text": text, "usage": {"input_tokens": 3, "output_tokens": 4, "total_tokens": 7}}

    @record(project=f"proj{XSS}")
    def root(text):
        evil(text)
        raise ValueError(XSS)

    with pytest.raises(ValueError):
        root(XSS)
    run = by_name(ledger, "root")
    ledger.create_feedback(run.id, key=XSS, score=1, comment=XSS)
    ledger.create_dataset(f"ds{XSS}", description=XSS)
    ledger.flush()
    return run


def assert_escaped(page):
    assert "<script>alert" not in page
    assert "&lt;script&gt;alert(&quot;x&quot;)&lt;/script&gt;" in page


def test_pages_escape_stored_content(ledger):
    run = seed(ledger)
    store = ledger.store
    pages = [
        render.page_projects(store),
        render.page_project(store, f"proj{XSS}"),
        render.page_trace(store, str(run.trace_id)),
        render.page_trace(store, str(run.trace_id), static=True),
        render.page_datasets(store),
    ]
    for page in pages:
        assert page.startswith("<!DOCTYPE html>")
        assert_escaped(page)
        assert "http://" not in page and "https://" not in page  # no external assets
        assert "Content-Security-Policy" in page
    ds = ledger.read_dataset(f"ds{XSS}")
    assert_escaped(render.page_dataset(store, str(ds.id)))


def test_project_page_totals_by_model_and_filters(ledger):
    seed(ledger)

    @record(kind="llm", metadata={"provider": "amazon_bedrock", "model": "anthropic.claude-3-haiku", "tokens_per_second": 80})
    def bedrock_call():
        return {"usage": {"input_tokens": 100, "output_tokens": 10, "total_tokens": 110, "input_token_details": {"cache_read": 90}}}

    @record(project=f"proj{XSS}", tags=["keep"])
    def other():
        bedrock_call()

    other()
    ledger.flush()
    rows = render.model_totals(ledger.store, ledger.read_project(f"proj{XSS}").id)
    by_model = {(r["provider"], r["model"]): r for r in rows}
    assert by_model[("ollama", "llama3.2")]["input_tokens"] == 3
    bed = by_model[("amazon_bedrock", "anthropic.claude-3-haiku")]
    assert (bed["input_tokens"], bed["cache_read_tokens"], bed["calls"]) == (100, 90, 1)
    assert bed["avg_tps"] == 80
    page = render.page_project(ledger.store, f"proj{XSS}")
    assert "amazon_bedrock" in page and "anthropic.claude-3-haiku" in page and "llama3.2" in page
    filtered = render.page_project(ledger.store, f"proj{XSS}", tag="keep")
    assert ">other<" in filtered and ">root<" not in filtered
    errors_only = render.page_project(ledger.store, f"proj{XSS}", errors=True)
    assert ">root<" in errors_only and ">other<" not in errors_only


def test_trace_page_tree_detail(ledger):
    run = seed(ledger)
    page = render.page_trace(ledger.store, str(run.trace_id))
    assert page.count("<details id=\"run-") == 2
    assert "timeline" in page and "Input tokens" in page and "ollama" in page
    assert "ValueError" in page


def test_assessment_page(ledger):
    from langtrail.assessment import assess

    ledger.create_dataset("d")
    ledger.create_examples(inputs=[{"x": 1}], outputs=[{"y": 1}], dataset_name="d")
    res = assess(lambda inputs: {"y": inputs["x"]}, data="d", scorers=[lambda outputs, expected_outputs: {"key": "eq", "score": outputs == expected_outputs}])
    page = render.page_assessment(ledger.store, res.assessment_name)
    assert "eq" in page and "<b>1</b>" in page
    assert res.assessment_name in render.page_dataset(ledger.store, str(ledger.read_dataset("d").id))


def test_server_binds_localhost_and_checks_host(ledger):
    run = seed(ledger)
    server = make_server(ledger.store, port=0)
    assert server.server_address[0] == "127.0.0.1"
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        def get(path, host=f"127.0.0.1:{port}"):
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request("GET", path, headers={"Host": host})
            resp = conn.getresponse()
            return resp.status, dict(resp.getheaders()), resp.read().decode()

        status, headers, body = get("/")
        assert status == 200 and "default-src 'none'" in headers["Content-Security-Policy"]
        assert headers["X-Content-Type-Options"] == "nosniff"
        assert get(f"/traces/{run.trace_id}")[0] == 200
        status, headers, _ = get(f"/export/{run.trace_id}")
        assert status == 200 and "attachment" in headers["Content-Disposition"]
        assert get("/traces/nope")[0] == 404
        assert get("/", host="evil.example:80")[0] == 403
    finally:
        server.shutdown()
        server.server_close()


def test_cli_commands(ledger, isolated_db, tmp_path, capsys):
    run = seed(ledger)
    assert main(["projects"]) == 0
    assert "proj<script>" in capsys.readouterr().out
    assert main(["traces", f"proj{XSS}", "--errors"]) == 0
    assert str(run.trace_id) in capsys.readouterr().out
    assert main(["show", str(run.trace_id)]) == 0
    out = capsys.readouterr().out
    assert "- root (chain)" in out and "[ollama llama3.2]" in out and "ERROR" in out
    out_file = tmp_path / "t.html"
    assert main(["export", str(run.trace_id), "-o", str(out_file)]) == 0
    exported = out_file.read_text()
    assert_escaped(exported)
    assert "langtrail by Chris Lindeman" in exported and "nothing on this page loads from the network" in exported
    assert main(["export", "missing", "-o", str(out_file)]) == 1
    assert main(["--db", str(isolated_db), "prune", "--older-than", "0"]) == 0
    assert "deleted 1 traces" in capsys.readouterr().out
    assert main(["projects", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)[0]["trace_count"] == 0


def test_import_does_not_load_http_clients():
    code = (
        "import sys, langtrail, langtrail.wrappers, langtrail.assessment, langtrail.integrations.litellm, langtrail.cli\n"
        "bad = [m for m in ('http.client', 'http.server', 'urllib.request', 'requests', 'httpx', 'aiohttp', 'urllib3',"
        " 'boto3', 'botocore', 'openai', 'anthropic', 'ollama', 'litellm', 'vllm', 'langsmith', 'langchain_core') if m in sys.modules]\n"
        "print(bad)\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip()
    assert out == "[]"


def test_run_node_without_client_context(ledger):
    with step("manual") as rt:
        child = rt.child("c")
        child.start_record()
        child.end(outputs={"ok": 1})
        child.finish_record()
    assert {r.name for r in all_runs(ledger)} == {"manual", "c"}
    assert isinstance(rt, RunNode)


def test_version_and_viewer_credit(ledger, capsys):
    import langtrail

    with pytest.raises(SystemExit) as exit_info:
        main(["--version"])
    assert exit_info.value.code == 0
    assert capsys.readouterr().out.strip() == f"langtrail {langtrail.__version__} by Chris Lindeman"
    assert langtrail.__author__ == "Chris Lindeman"
    page = render.page_projects(ledger.store)
    assert "langtrail by Chris Lindeman" in page and "nothing on this page loads from the network" in page


@pytest.mark.skipif(os.name != "posix", reason="POSIX file permissions")
def test_an_exported_trace_is_for_the_owner_only(ledger, tmp_path):
    run = seed(ledger)
    fresh, earlier = tmp_path / "fresh.html", tmp_path / "earlier.html"
    previous = os.umask(0o022)  # the usual default: a new file is readable by every account
    try:
        earlier.write_text("an export made by an older version")
        os.chmod(earlier, 0o644)
        for target in (fresh, earlier):
            assert main(["export", str(run.trace_id), "-o", str(target)]) == 0
            assert stat.S_IMODE(target.stat().st_mode) == 0o600
            assert "langtrail by Chris Lindeman" in target.read_text()
    finally:
        os.umask(previous)


def raw_request(port, data):
    """Send bytes that need not be a valid request; return whatever comes back."""
    with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
        sock.sendall(data)
        reply = b""
        while chunk := sock.recv(65536):
            reply += chunk
    return reply


def test_the_viewer_log_leaves_out_what_was_searched_for(ledger, caplog):
    seed(ledger)
    server = make_server(ledger.store, port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with caplog.at_level(logging.DEBUG, logger="langtrail.viewer.server"):
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request("GET", "/?q=SEARCHED-FOR&errors=1#SEARCHED-FOR", headers={"Host": f"127.0.0.1:{port}"})
            assert conn.getresponse().status == 200
            conn.close()
            assert b"400" in raw_request(port, b"NONSENSE SEARCHED-FOR one two three\r\n\r\n")
    finally:
        server.shutdown()
        server.server_close()
    lines = [r.getMessage() for r in caplog.records]
    assert any('"GET / HTTP/1.1" 200' in line for line in lines), lines
    assert any("code 400" in line for line in lines), lines
    assert "SEARCHED-FOR" not in caplog.text

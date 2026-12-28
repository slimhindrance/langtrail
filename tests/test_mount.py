# Copyright 2026 Chris Lindeman
# SPDX-License-Identifier: Apache-2.0
"""The viewer served by another application: ``langtrail.viewer.respond`` and ``wsgi_app``."""

import datetime as dt
import http.client
import io
import logging
import re
import threading
import uuid
from urllib.parse import quote
from wsgiref.simple_server import WSGIRequestHandler, make_server as make_wsgi_server
from wsgiref.util import setup_testing_defaults
from wsgiref.validate import validator

import pytest

from langtrail import ledger_context, record
from langtrail.viewer import Response, respond, wsgi_app
from langtrail.viewer.app import SECURITY_HEADERS, clean_prefix
from langtrail.viewer.server import make_server


@record(name="tools/search")
def search(question):
    return {"hits": [f"found for {question}"]}


@record
def answer(question):
    return search(question)["hits"][0]


@pytest.fixture
def seeded(ledger):
    """Two projects, a trace in each, one trace with runs in both, and a dataset."""
    with ledger_context(ledger=ledger, project="alpha"):
        answer("ALPHA-QUESTION")
    with ledger_context(ledger=ledger, project="beta"):
        answer("BETA-QUESTION")
    now = dt.datetime.now(dt.timezone.utc)
    root, child = uuid.uuid4(), uuid.uuid4()
    ledger.create_run("handoff", {"q": "SHARED-QUESTION"}, "chain", id=root, project="alpha", start_time=now)
    ledger.create_run("receiver", {"q": "SHARED-QUESTION"}, "chain", id=child, project="beta", trace_id=root, parent_run_id=root, start_time=now)
    ledger.update_run(child, outputs={"a": 1}, end_time=now)
    ledger.update_run(root, outputs={"a": 1}, end_time=now)
    ledger.create_dataset("examples", description="a dataset")
    ledger.flush()
    store = ledger.store
    trace = {
        row["name"]: row["trace_id"]
        for row in store.query("SELECT r.trace_id, p.name FROM runs r JOIN projects p ON p.id = r.project_id WHERE r.name = 'answer'")
    }
    return store, {"alpha": trace["alpha"], "beta": trace["beta"], "both": str(root)}


def only_alpha(project):
    return project == "alpha"


def links(body):
    """Every link and form target in a page, except those that stay on the page."""
    found = re.findall(r'(?:href|action)="([^"]*)"', body.decode("utf-8"))
    return [link for link in found if not link.startswith("#")]


# ------------------------------------------------------------------ respond
def test_every_page_is_there_for_someone_who_may_see_everything(seeded):
    store, trace = seeded
    pages = [
        "/", "", "/projects/alpha", "/projects/alpha?q=ALPHA", "/projects/alpha/map", "/projects/alpha/components/answer",
        f"/traces/{trace['alpha']}", f"/traces/{trace['both']}", f"/export/{trace['alpha']}", "/datasets",
    ]
    for path in pages:
        response = respond(store, path, can_read=True)
        assert isinstance(response, Response) and response.status == 200, path
        assert isinstance(response.body, bytes) and b"langtrail" in response.body
        headers = dict(response.headers)
        assert headers["Content-Type"] == "text/html; charset=utf-8"
        for name, value in SECURITY_HEADERS:
            assert headers[name] == value
    assert "attachment" in dict(respond(store, f"/export/{trace['alpha']}", can_read=True).headers)["Content-Disposition"]
    assert respond(store, "/nothing/here", can_read=True).status == 404
    assert respond(store, "/projects/alpha", "q=ALPHA", can_read=True).body == respond(store, "/projects/alpha?q=ALPHA", can_read=True).body


def test_the_pages_are_the_ones_langtrail_serve_shows(seeded):
    store, trace = seeded
    server = make_server(store, port=0)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        for path in ["/", "/projects/alpha", "/projects/alpha/map", f"/traces/{trace['both']}", "/datasets", "/missing"]:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request("GET", path, headers={"Host": f"127.0.0.1:{port}"})
            served = conn.getresponse()
            body, headers = served.read(), dict(served.getheaders())
            conn.close()
            ours = respond(store, path, can_read=True)
            assert (served.status, body) == (ours.status, ours.body), path
            for name, value in ours.headers:
                assert headers[name] == value
    finally:
        server.shutdown()
        server.server_close()


def test_every_link_starts_with_the_prefix(seeded):
    store, trace = seeded
    paths = ["/", "/projects/alpha", "/projects/alpha/map", "/projects/alpha/components/answer", f"/traces/{trace['alpha']}", "/datasets", "/missing"]
    for path in paths:
        mounted = links(respond(store, path, can_read=True, prefix="/tools/traces").body)
        assert mounted and all(link.startswith("/tools/traces/") for link in mounted), (path, mounted)
        plain = links(respond(store, path, can_read=True).body)  # and the prefix is gone again afterwards
        assert plain == [link.removeprefix("/tools/traces") for link in mounted]


@pytest.mark.parametrize(
    ("prefix", "cleaned"),
    [
        ("", ""), ("/", ""), ("traces", "/traces"), ("/traces/", "/traces"), ("/a//b/", "/a/b"),
        ("//elsewhere.example/x", "/elsewhere.example/x"),  # never a link that leaves the site
        ('/a"><script>', "/a%22%3E%3Cscript%3E"),
        ("/æ b", "/%C3%A6%20b"),
    ],
)
def test_a_prefix_is_made_safe_to_put_in_a_link(seeded, prefix, cleaned):
    store, _ = seeded
    assert clean_prefix(prefix) == cleaned
    body = respond(store, "/", can_read=True, prefix=prefix).body
    assert all(link.startswith(cleaned + "/") for link in links(body))
    assert b"<script>" not in body.replace(b"<script>window", b"")  # nothing of the prefix arrives as markup


def test_someone_limited_to_a_project_sees_that_project_only(seeded):
    store, trace = seeded

    def get(path):
        return respond(store, path, can_read=only_alpha)

    home = get("/").body
    assert b"alpha" in home and b"beta" not in home
    for path in ["/projects/alpha", "/projects/alpha/map", "/projects/alpha/components/answer", f"/traces/{trace['alpha']}", f"/export/{trace['alpha']}"]:
        assert get(path).status == 200, path
    hidden = [
        "/projects/beta", "/projects/beta?q=BETA", "/projects/beta/map", "/projects/beta/components/answer", "/assessments/beta",
        f"/traces/{trace['beta']}", f"/export/{trace['beta']}",
        f"/traces/{trace['both']}", f"/export/{trace['both']}",  # whole or not at all
        "/datasets", "/datasets/anything",
    ]
    for path in hidden:
        response = get(path)
        assert response.status == 404, path
        assert b"QUESTION" not in response.body and b"receiver" not in response.body
    # What may not be seen gets the answer of what is not there.
    assert get("/projects/beta").body.replace(b"beta", b"gamma") == get("/projects/gamma").body
    assert get(f"/traces/{trace['beta']}").body.replace(trace["beta"].encode(), b"x") == get("/traces/x").body
    # The link to datasets is offered only to someone who can open it.
    assert b"/datasets" not in get("/").body and b"/datasets" in respond(store, "/", can_read=True).body
    assert b"/datasets" in respond(store, "/", can_read=True).body  # and limiting one page does not limit the next


def test_who_may_see_what_has_to_be_said(seeded):
    store, _ = seeded
    with pytest.raises(TypeError):
        respond(store, "/")  # no default
    for nothing in (None, False, "alpha", ["alpha"]):
        with pytest.raises(TypeError, match="can_read"):
            respond(store, "/", can_read=nothing)


def test_a_failing_can_read_is_the_applications_to_handle(seeded):
    store, trace = seeded

    def broken(project):
        raise LookupError("the directory is down")

    with pytest.raises(LookupError):
        respond(store, "/projects/alpha", can_read=broken)
    assert links(respond(store, "/", can_read=True, prefix="/p").body)[0].startswith("/p/")  # nothing left behind by the failure
    assert links(respond(store, "/", can_read=True).body)[0] == "/"


def test_a_component_whose_name_has_a_slash(seeded):
    store, _ = seeded
    page = respond(store, "/projects/alpha/map", can_read=True).body.decode()
    assert "/projects/alpha/components/tools%2Fsearch" in page
    as_sent = respond(store, "/projects/alpha/components/tools%2Fsearch", can_read=True)
    decoded = respond(store, "/projects/alpha/components/tools/search", can_read=True)  # what a server may hand over
    assert as_sent.status == decoded.status == 200 and as_sent.body == decoded.body
    assert b"ALPHA-QUESTION" in as_sent.body


# --------------------------------------------------------------------- WSGI
def call(app, path="/", *, method="GET", script_name="", query="", **more):
    """Call a WSGI application the way a server would, with the standard library's own checks around it."""
    environ = {"REQUEST_METHOD": method, "SCRIPT_NAME": script_name, "PATH_INFO": path, "QUERY_STRING": query, **more}
    setup_testing_defaults(environ)
    environ["wsgi.errors"] = io.StringIO()
    seen = {}

    def start_response(status, headers, exc_info=None):
        seen.update(status=int(status.split()[0]), headers=dict(headers))
        return lambda data: None

    result = validator(app)(environ, start_response)
    try:
        body = b"".join(result)
    finally:
        result.close()
    return seen["status"], seen["headers"], body


def test_the_wsgi_application_serves_the_viewer(seeded):
    store, trace = seeded
    app = wsgi_app(store, access=lambda environ: True)
    status, headers, body = call(app, "/")
    assert status == 200 and headers["Content-Length"] == str(len(body)) and b"alpha" in body and b"beta" in body
    for name, value in SECURITY_HEADERS:
        assert headers[name] == value
    assert call(app, f"/traces/{trace['both']}")[0] == 200
    assert b"ALPHA-QUESTION" in call(app, "/projects/alpha/components/answer", query="q=ALPHA")[2]
    assert b"ALPHA-QUESTION" not in call(app, "/projects/alpha/components/answer", query="q=nothing-like-it")[2]  # the query arrives
    assert call(app, "/projects/alpha/components/tools/search")[0] == 200  # WSGI hands the path over decoded
    assert call(app, "/missing")[0] == 404
    # HEAD: the headers of GET and no body.
    head = call(app, "/", method="HEAD")
    assert head[0] == 200 and head[2] == b"" and head[1]["Content-Length"] == str(len(body))
    # Nothing but reading.
    for method in ("POST", "PUT", "DELETE"):
        status, headers, refused = call(app, "/", method=method)
        assert status == 405 and headers["Allow"] == "GET, HEAD" and b"alpha" not in refused


def test_the_wsgi_application_links_to_where_it_is_mounted(seeded):
    store, _ = seeded
    app = wsgi_app(store, access=lambda environ: True)
    assert all(link.startswith("/tools/traces/") for link in links(call(app, "/", script_name="/tools/traces")[2]))
    assert links(call(app, "/")[2])[0] == "/"
    fixed = wsgi_app(store, access=lambda environ: True, prefix="/behind/a/proxy")
    assert all(link.startswith("/behind/a/proxy/") for link in links(call(fixed, "/", script_name="/ignored")[2]))


def test_access_decides_every_request(seeded, caplog):
    store, trace = seeded
    users = {"ada": True, "bo": only_alpha}
    app = wsgi_app(store, access=lambda environ: users.get(environ.get("REMOTE_USER")))

    def get(user, path):
        extra = {"REMOTE_USER": user} if user else {}
        return call(app, path, **extra)

    assert get("ada", "/projects/beta")[0] == 200 and get("ada", "/datasets")[0] == 200
    assert get("bo", "/projects/alpha")[0] == 200
    assert get("bo", "/projects/beta")[0] == 404 and get("bo", f"/traces/{trace['both']}")[0] == 404 and get("bo", "/datasets")[0] == 404
    assert b"beta" not in get("bo", "/")[2]
    for nobody in (None, "mallory"):  # not signed in, or not somebody this application lets in
        status, headers, body = get(nobody, "/")
        assert status == 403 and body == b"forbidden" and headers["Content-Type"].startswith("text/plain")

    def broken(environ):
        raise LookupError("the directory is down")

    with caplog.at_level(logging.ERROR, logger="langtrail.viewer.app"):
        status, _, body = call(wsgi_app(store, access=broken), "/")
    assert status == 500 and body == b"internal error"  # nothing is shown when it cannot be decided
    assert any("viewer error" in r.getMessage() for r in caplog.records)


def test_access_has_no_default(seeded):
    store, _ = seeded
    with pytest.raises(TypeError):
        wsgi_app(store)
    with pytest.raises(TypeError, match="access"):
        wsgi_app(store, access=None)


def test_a_project_name_outside_ascii_over_wsgi(ledger):
    with ledger_context(ledger=ledger, project="café ünï"):
        answer("hello")
    ledger.flush()
    app = wsgi_app(ledger.store, access=lambda environ: True)
    path_info = "/projects/café ünï".encode().decode("latin-1")  # how a WSGI server passes a UTF-8 path
    status, _, body = call(app, path_info)
    assert status == 200 and "café ünï".encode() in body
    assert f'/projects/{quote("café ünï", safe="")}'.encode() in call(app, "/")[2]


class QuietHandler(WSGIRequestHandler):
    def log_message(self, format, *args):  # noqa: A002 - stdlib signature
        pass


def test_the_wsgi_application_behind_a_real_server(seeded, tmp_path):
    store, trace = seeded
    app = wsgi_app(store.path, access=lambda environ: only_alpha)  # by path: it opens the database itself
    server = make_wsgi_server("127.0.0.1", 0, app, handler_class=QuietHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        def get(path):
            conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
            conn.request("GET", path)
            response = conn.getresponse()
            return response.status, dict(response.getheaders()), response.read()

        status, headers, body = get("/projects/alpha/components/answer?q=ALPHA")
        assert status == 200 and b"ALPHA-QUESTION" in body and "default-src 'none'" in headers["Content-Security-Policy"]
        assert get("/projects/beta")[0] == 404 and get(f"/traces/{trace['both']}")[0] == 404
    finally:
        server.shutdown()
        server.server_close()

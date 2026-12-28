# Copyright 2026 Chris Lindeman
# SPDX-License-Identifier: Apache-2.0

"""The viewer as a part of another application.

``langtrail serve`` is a viewer for one person on one machine: it listens on
127.0.0.1 and asks nobody who they are. An application that already signs
people in can show the same pages itself instead:

* :func:`respond` answers one request with a page. Call it from a route of the
  application, once the application knows who is asking.
* :func:`wsgi_app` wraps that as a WSGI application, for servers and
  frameworks that mount one.

Either way the application does the sign-in and says, for every request, what
that person may see. langtrail only builds the pages: it keeps no sessions,
sets no cookies and writes nothing.
"""

from __future__ import annotations

import logging
import os
from http import HTTPStatus
from typing import Any, Callable, Iterable, NamedTuple, Optional, Union
from urllib.parse import parse_qs, quote, unquote

from langtrail.store import Store
from langtrail.viewer import callmap, render

logger = logging.getLogger(__name__)

#: What a caller may see: ``True`` for everything, or a function that is given
#: a project name and says whether this caller may read that project.
CanRead = Union[bool, Callable[[str], bool]]

#: Sent with every page. The pages load nothing from anywhere and must not be
#: framed, cached or sniffed; an application that builds its own response from
#: :func:`respond` has to pass these on.
SECURITY_HEADERS: tuple[tuple[str, str], ...] = (
    ("Content-Security-Policy", render.CSP),
    ("X-Content-Type-Options", "nosniff"),
    ("Referrer-Policy", "no-referrer"),
    ("X-Frame-Options", "DENY"),
    ("Cache-Control", "no-store"),
)


class Response(NamedTuple):
    """What :func:`respond` hands back: enough to build a response in any framework."""

    status: int
    headers: list[tuple[str, str]]
    body: bytes


def _split(target: str) -> tuple[str, list[str], dict[str, str]]:
    """``/a/b%20c?x=1`` as its path, its decoded segments and its query."""
    path, _, query = target.partition("?")
    segments = [unquote(s) for s in path.split("/") if s]
    return path, segments, {k: v[-1] for k, v in parse_qs(query).items()}


def route(store: Store, target: str) -> tuple[int, str, Optional[dict]]:
    """The page for ``target`` (a path, with its query string if it has one).

    Returns the status, the HTML and any extra headers. No permissions are
    applied here: this is the whole viewer, as ``langtrail serve`` shows it.
    """
    path, segments, query = _split(target)

    def number(key: str, default: int) -> int:
        try:
            return max(0, int(query.get(key, default)))
        except ValueError:
            return default

    page: Optional[str] = None
    extra = None
    if not segments:
        page = render.page_projects(store)
    elif segments[0] == "projects" and len(segments) == 2:
        page = render.page_project(
            store, segments[1], q=query.get("q", ""), tag=query.get("tag", ""), errors=query.get("errors") == "1", offset=number("offset", 0)
        )
    elif segments[0] == "projects" and len(segments) == 3 and segments[2] == "map":
        page = callmap.page_map(store, segments[1], traces=number("traces", callmap.DEFAULT_TRACES))
    elif segments[0] == "projects" and len(segments) >= 4 and segments[2] == "components":
        # A component is named after its runs, and a run's name may contain "/". Some servers
        # hand over the path already decoded, so everything after "components" is the name.
        page = callmap.page_component(
            store,
            segments[1],
            "/".join(segments[3:]),
            caller=query.get("caller", ""),
            entry=query.get("entry") == "1",
            q=query.get("q", ""),
            errors=query.get("errors") == "1",
            offset=number("offset", 0),
        )
    elif segments[0] == "traces" and len(segments) == 2:
        page = render.page_trace(store, segments[1])
    elif segments[0] == "export" and len(segments) == 2:
        page = render.page_trace(store, segments[1], static=True)
        safe_id = "".join(c for c in segments[1] if c.isalnum() or c == "-")[:36]
        extra = {"Content-Disposition": f'attachment; filename="trace-{safe_id}.html"'}
    elif segments == ["datasets"]:
        page = render.page_datasets(store)
    elif segments[0] == "datasets" and len(segments) == 2:
        page = render.page_dataset(store, segments[1])
    elif segments[0] == "assessments" and len(segments) == 2:
        page = render.page_assessment(store, segments[1])
    if page is None:
        return HTTPStatus.NOT_FOUND, render.page_not_found(path), None
    return HTTPStatus.OK, page, extra


def _may_see(store: Store, segments: list[str], can_read: Callable[[str], bool]) -> bool:
    """Whether a caller limited to some projects may be shown this page."""
    if not segments:
        return True  # the list of projects, which is filtered instead
    kind = segments[0]
    if kind in ("projects", "assessments") and len(segments) >= 2:
        # An assessment's runs are stored as a project of the same name.
        return bool(can_read(segments[1]))
    if kind in ("traces", "export") and len(segments) == 2:
        names = [
            row["name"]
            for row in store.query(
                "SELECT DISTINCT p.name FROM runs r LEFT JOIN projects p ON p.id = r.project_id WHERE r.trace_id = ?",
                (segments[1],),
            )
        ]
        # A trace is shown whole or not at all: every project it has runs in must be readable.
        return all(name is not None and can_read(name) for name in names)
    # Datasets do not belong to a project, so they need can_read=True. Anything else does not exist.
    return kind != "datasets"


def clean_prefix(prefix: str) -> str:
    """``prefix`` as it goes in front of every link: ``""`` or ``/one/two``, percent-encoded.

    Doubled slashes are folded, so a prefix can never turn a link into one
    that leaves the site (``//elsewhere.example/...``).
    """
    return "".join("/" + quote(part, safe="") for part in str(prefix or "").split("/") if part)


def respond(store: Store, path: str, query: str = "", *, can_read: CanRead, prefix: str = "") -> Response:
    """Answer ``GET path`` with a page of the viewer.

    ``path`` is the part of the request path that belongs to the viewer (what
    comes after ``prefix``), percent-encoded as it arrived if the application
    can supply that; ``"/"`` or ``""`` is the list of projects. ``query`` is
    the query string, without the ``?``.

    ``can_read`` says what the person asking may see, and has no default: pass
    ``True`` for everything, or a function that takes a project name and
    returns whether this person may read that project. With a function, the
    list of projects shows only those it allows, a trace is shown only if
    every project it has runs in is allowed, datasets are not shown, and a
    page the person may not see gets the same answer as one that does not
    exist.

    ``prefix`` is where the application serves the viewer, such as
    ``"/traces"``; every link in the page starts with it.

    Returns the status, the headers and the body. Send the headers on: they
    are what keeps the page from being framed, cached or loading anything.
    Deciding who is asking, and logging that they did, is the application's.
    """
    if can_read is not True and not callable(can_read):
        raise TypeError("can_read must be True (everything) or a function that takes a project name")
    target = path or "/"
    if "?" not in target and query:
        target = f"{target}?{query}"
    shown_path, segments, _ = _split(target)
    limited = can_read is not True
    tokens = (render.URL_PREFIX.set(clean_prefix(prefix)), render.NAV_DATASETS.set(not limited))
    try:
        extra: Optional[dict] = None
        if limited and not _may_see(store, segments, can_read):  # type: ignore[arg-type]
            status, page = HTTPStatus.NOT_FOUND, render.page_not_found(shown_path)
        elif limited and not segments:
            status, page = HTTPStatus.OK, render.page_projects(store, visible=can_read)  # type: ignore[arg-type]
        else:
            status, page, extra = route(store, target)
    finally:
        render.URL_PREFIX.reset(tokens[0])
        render.NAV_DATASETS.reset(tokens[1])
    headers = [("Content-Type", "text/html; charset=utf-8"), *SECURITY_HEADERS, *(extra or {}).items()]
    return Response(int(status), headers, page.encode("utf-8"))


def _plain(status: HTTPStatus, text: str, extra: Iterable[tuple[str, str]] = ()) -> Response:
    return Response(int(status), [("Content-Type", "text/plain; charset=utf-8"), *SECURITY_HEADERS, *extra], text.encode("utf-8"))


def _wsgi_path(environ: dict) -> str:
    """PATH_INFO as a percent-encoded path. (WSGI hands it over decoded, as bytes in a latin-1 string.)"""
    return quote(str(environ.get("PATH_INFO") or "/").encode("latin-1", "replace"), safe="/")


def wsgi_app(
    store: Union[Store, str, "os.PathLike[str]"],
    *,
    access: Callable[[dict], Any],
    prefix: Optional[str] = None,
) -> Callable[[dict, Callable[..., Any]], list[bytes]]:
    """The viewer as a WSGI application, to mount inside another one.

    ``access`` is called with the WSGI environment of every request and
    decides what that request may see. It has no default. It returns ``True``
    (everything), a function that takes a project name (see :func:`respond`),
    or anything else, ``None`` and ``False`` included, to refuse the request
    with 403. The sign-in itself belongs to the application or the server in
    front: ``access`` reads what they left in the environment, such as
    ``REMOTE_USER``.

    Links start with ``prefix``, or with ``SCRIPT_NAME`` (where the server
    says this application is mounted) if no prefix is given. Only GET and
    HEAD are answered.
    """
    if not callable(access):
        raise TypeError("access must be a function that takes the WSGI environment")
    the_store = store if isinstance(store, Store) else Store(store)

    def application(environ: dict, start_response: Callable[..., Any]) -> list[bytes]:
        method = environ.get("REQUEST_METHOD", "GET")
        try:
            if method not in ("GET", "HEAD"):
                response = _plain(HTTPStatus.METHOD_NOT_ALLOWED, "method not allowed", [("Allow", "GET, HEAD")])
            else:
                can_read = access(environ)
                if can_read is not True and not callable(can_read):
                    response = _plain(HTTPStatus.FORBIDDEN, "forbidden")
                else:
                    mount = environ.get("SCRIPT_NAME", "") if prefix is None else prefix
                    response = respond(
                        the_store, _wsgi_path(environ), environ.get("QUERY_STRING", ""), can_read=can_read, prefix=mount
                    )
        except Exception:
            # Nothing is shown when the answer cannot be worked out, including when ``access`` itself fails.
            logger.exception("viewer error")
            response = _plain(HTTPStatus.INTERNAL_SERVER_ERROR, "internal error")
        status = HTTPStatus(response.status)
        start_response(f"{status.value} {status.phrase}", [*response.headers, ("Content-Length", str(len(response.body)))])
        return [] if method == "HEAD" else [response.body]

    return application

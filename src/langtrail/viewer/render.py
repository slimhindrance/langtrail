# Copyright 2026 Chris Lindeman
# SPDX-License-Identifier: Apache-2.0

"""HTML pages for the record viewer. Every stored value is escaped; pages load nothing external."""

from __future__ import annotations

import contextvars
import datetime as dt
import html
import json
from typing import Any, Callable, Iterable, Optional
from urllib.parse import quote, urlencode

from langtrail._version import __author__, __version__
from langtrail.store import Store, like_pattern

CSP = (
    "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src data:; "
    "base-uri 'none'; form-action 'self'; frame-ancestors 'none'"
)
# frame-ancestors only works as an HTTP header (the server sends CSP); browsers
# ignore it, with a console error, in a <meta> tag such as an exported file's.
META_CSP = CSP.replace("; frame-ancestors 'none'", "")

CSS = """
:root{--bg:#fbfbfa;--fg:#1d1f21;--muted:#5f6368;--line:#dcdcd8;--panel:#ffffff;--accent:#2f5d8a;
--err:#b3261e;--ok:#1e7a3c;--bar:#7aa6d2;--bar-llm:#d08b3a;--bar-err:#d06a63;--code:#f3f3f0}
@media (prefers-color-scheme: dark){:root{--bg:#16181a;--fg:#e4e4e1;--muted:#9aa0a6;--line:#33363a;
--panel:#1e2124;--accent:#8ab4e0;--err:#f28b82;--ok:#81c995;--bar:#4f7ca8;--bar-llm:#c08040;--bar-err:#b5524c;--code:#25282c}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif}
header{display:flex;gap:18px;align-items:baseline;padding:12px 24px;border-bottom:1px solid var(--line);background:var(--panel)}
header .brand{font-weight:600}
header a{color:var(--accent);text-decoration:none}
main{padding:18px 24px;max-width:1400px}
h1{font-size:20px;margin:0 0 4px}h2{font-size:16px;margin:22px 0 8px}h3{font-size:14px;margin:14px 0 6px}
a{color:var(--accent)}
.muted{color:var(--muted)}.err{color:var(--err)}.ok{color:var(--ok)}
table{border-collapse:collapse;width:100%;background:var(--panel);border:1px solid var(--line)}
th,td{padding:6px 9px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}
th{font-weight:600;font-size:12px;color:var(--muted);text-transform:uppercase;letter-spacing:.03em}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}
tr:last-child td{border-bottom:none}
pre{background:var(--code);padding:8px 10px;border-radius:4px;overflow:auto;max-height:480px;white-space:pre-wrap;word-break:break-word;margin:4px 0;font:12px/1.4 ui-monospace,SFMono-Regular,Menlo,monospace}
.tiles{display:flex;flex-wrap:wrap;gap:10px;margin:10px 0}
.tile{background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:8px 12px;min-width:120px}
.tile b{display:block;font-size:18px;font-variant-numeric:tabular-nums}
.tile span{font-size:12px;color:var(--muted)}
.badge{display:inline-block;font-size:11px;padding:1px 6px;border-radius:9px;border:1px solid var(--line);color:var(--muted);margin-right:4px}
.badge.llm{border-color:var(--bar-llm);color:var(--bar-llm)}.badge.err{border-color:var(--err);color:var(--err)}
form.filters{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin:10px 0}
form.filters input[type=text]{padding:4px 6px;border:1px solid var(--line);background:var(--panel);color:var(--fg);border-radius:4px}
form.filters button{padding:4px 10px}
.tree details{margin:0;border-left:1px solid var(--line);padding-left:10px}
.tree>details{border-left:none;padding-left:0}
.tree summary{cursor:pointer;list-style:none;padding:4px 0;display:grid;grid-template-columns:minmax(260px,1.3fr) minmax(200px,2fr) 90px;gap:10px;align-items:center}
.tree summary::-webkit-details-marker{display:none}
.tree summary .name::before{content:"\\25B8 ";color:var(--muted)}
.tree details[open]>summary .name::before{content:"\\25BE "}
.timeline{position:relative;height:10px;background:var(--code);border-radius:3px}
.timeline span{position:absolute;top:0;bottom:0;background:var(--bar);border-radius:3px;min-width:2px}
.timeline span.llm{background:var(--bar-llm)}.timeline span.err{background:var(--bar-err)}
.detail{background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:8px 12px;margin:4px 0 10px}
.detail dl{display:grid;grid-template-columns:max-content 1fr;gap:2px 14px;margin:4px 0}
.detail dt{color:var(--muted)}.detail dd{margin:0}
.msg{border-left:3px solid var(--line);padding:2px 8px;margin:6px 0}
.msg .role{font-size:11px;text-transform:uppercase;color:var(--muted);letter-spacing:.04em}
.msg.assistant{border-color:var(--bar-llm)}.msg.system{border-color:var(--accent)}
.block-label{font-size:11px;color:var(--muted)}
footer{padding:16px 24px;color:var(--muted);font-size:12px}
@media print{header nav,form.filters,footer{display:none}body{background:#fff;color:#000}
pre{max-height:none}.tree summary{grid-template-columns:1.3fr 2fr 90px}
details>*{display:block}details::details-content{content-visibility:visible;display:contents}
.timeline span{-webkit-print-color-adjust:exact;print-color-adjust:exact}}
"""

PRINT_JS = (
    "window.addEventListener('beforeprint',function(){document.querySelectorAll('details')"
    ".forEach(function(d){d.setAttribute('data-was-open',d.open?'1':'0');d.open=true;});});"
    "window.addEventListener('afterprint',function(){document.querySelectorAll('details')"
    ".forEach(function(d){d.open=d.getAttribute('data-was-open')==='1';});});"
)


# ------------------------------------------------------------------ helpers
def e(value: Any) -> str:
    """Escape any value for HTML text or attribute context."""
    if value is None:
        return ""
    return html.escape(str(value), quote=True)


# Where the viewer is served when another application shows it (langtrail.viewer.respond
# sets this for the length of one page): "" at the top of a site, or "/some/path".
URL_PREFIX: contextvars.ContextVar[str] = contextvars.ContextVar("langtrail_url_prefix", default="")


def url(*parts: Any, **query: Any) -> str:
    path = URL_PREFIX.get() + "/" + "/".join(quote(str(p), safe="") for p in parts)
    q = {k: v for k, v in query.items() if v not in (None, "", False)}
    return path + ("?" + urlencode(q) if q else "")


def _loads(text: Optional[str], default: Any = None) -> Any:
    if text is None:
        return default
    try:
        return json.loads(text)
    except ValueError:
        return default


def pretty(value: Any) -> str:
    return e(json.dumps(value, indent=2, ensure_ascii=False, default=str, sort_keys=False))


def parse_ts(value: Optional[str]) -> Optional[dt.datetime]:
    if not value:
        return None
    try:
        return dt.datetime.fromisoformat(value)
    except ValueError:
        return None


def fmt_time(value: Optional[str]) -> str:
    when = parse_ts(value)
    return when.strftime("%Y-%m-%d %H:%M:%S UTC") if when else ""


def fmt_int(value: Any) -> str:
    if value is None or value == "":
        return ""
    try:
        return f"{int(value):,}"
    except (TypeError, ValueError):
        return e(value)


def fmt_secs(seconds: Optional[float]) -> str:
    if seconds is None:
        return ""
    if seconds < 1:
        return f"{seconds * 1000:.0f} ms"
    return f"{seconds:.2f} s"


def fmt_rate(value: Any) -> str:
    if value is None or value == "":
        return ""
    try:
        return f"{float(value):,.1f}"
    except (TypeError, ValueError):
        return e(value)


def fmt_score(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.3f}".rstrip("0").rstrip(".") if value != int(value) else str(int(value))
    return e(value)


def latency(row: dict) -> Optional[float]:
    start, end = parse_ts(row.get("start_time")), parse_ts(row.get("end_time"))
    if start and end:
        return (end - start).total_seconds()
    return None


def tokens_per_second(row: dict, metadata: dict) -> Optional[float]:
    if metadata.get("tokens_per_second") is not None:
        try:
            return float(metadata["tokens_per_second"])
        except (TypeError, ValueError):
            return None
    secs = latency(row)
    out = row.get("output_tokens")
    if row.get("kind") == "llm" and out and secs:
        return out / secs
    return None


# Extra links for the navigation bar, as ready-made HTML. Empty for ``langtrail
# serve``; the collector sets it per request for callers who may see more pages.
NAV_EXTRA: contextvars.ContextVar[str] = contextvars.ContextVar("langtrail_nav_extra", default="")
# False while a page is built for somebody who is not shown datasets, so the link is not offered.
NAV_DATASETS: contextvars.ContextVar[bool] = contextvars.ContextVar("langtrail_nav_datasets", default=True)


def layout(title: str, body: str, *, nav: bool = True) -> str:
    datasets = f' &nbsp; <a href="{url("datasets")}">Datasets</a>' if NAV_DATASETS.get() else ""
    nav_html = f'<nav><a href="{url()}">Projects</a>{datasets}{NAV_EXTRA.get()}</nav>' if nav else ""
    return (
        "<!DOCTYPE html><html lang=\"en\"><head><meta charset=\"utf-8\">"
        f'<meta http-equiv="Content-Security-Policy" content="{e(META_CSP)}">'
        '<meta name="referrer" content="no-referrer">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{e(title)} · langtrail</title><style>{CSS}</style></head><body>"
        f'<header><span class="brand">langtrail</span>{nav_html}</header>'
        f"<main>{body}</main>"
        f'<footer>langtrail by {e(__author__)} · version {e(__version__)} · local record viewer · nothing on this page loads from the network</footer>'
        f"<script>{PRINT_JS}</script></body></html>"
    )


def tile(label: str, value: str) -> str:
    return f'<div class="tile"><b>{value}</b><span>{e(label)}</span></div>'


def table(headers: Iterable[tuple[str, bool]], rows: list[str], empty: str = "Nothing recorded yet.") -> str:
    head = "".join(f'<th class="num">{e(h)}</th>' if num else f"<th>{e(h)}</th>" for h, num in headers)
    if not rows:
        return f'<p class="muted">{e(empty)}</p>'
    return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table>"


def td(value: str, num: bool = False) -> str:
    return f'<td class="num">{value}</td>' if num else f"<td>{value}</td>"


# ------------------------------------------------------------ model totals
MODEL_TOTALS_SQL = """
SELECT COALESCE(provider, '') AS provider, COALESCE(model, '') AS model,
       COUNT(*) AS calls, SUM(error IS NOT NULL) AS errors,
       COALESCE(SUM(input_tokens), 0) AS input_tokens, COALESCE(SUM(output_tokens), 0) AS output_tokens,
       COALESCE(SUM(total_tokens), 0) AS total_tokens,
       COALESCE(SUM(cache_read_tokens), 0) AS cache_read_tokens,
       COALESCE(SUM(cache_creation_tokens), 0) AS cache_creation_tokens,
       AVG(CASE WHEN end_time IS NOT NULL
                THEN (julianday(end_time) - julianday(start_time)) * 86400.0 END) AS avg_latency,
       AVG(CAST(json_extract(extra, '$.metadata.tokens_per_second') AS REAL)) AS avg_tps
FROM runs
WHERE kind IN ('llm', 'embedding') {where}
GROUP BY provider, model
ORDER BY total_tokens DESC, calls DESC
"""


def model_totals(store: Store, project_id: Optional[str] = None) -> list[dict]:
    if project_id is None:
        return store.query(MODEL_TOTALS_SQL.format(where=""))
    return store.query(MODEL_TOTALS_SQL.format(where="AND project_id = ?"), (str(project_id),))


def model_totals_for(store: Store, project_ids: list[str]) -> list[dict]:
    """Usage totals over several projects (and only those)."""
    if not project_ids:
        return []
    marks = ",".join("?" for _ in project_ids)
    return store.query(MODEL_TOTALS_SQL.format(where=f"AND project_id IN ({marks})"), project_ids)


def model_totals_table(rows: list[dict]) -> str:
    headers = [
        ("Provider", False), ("Model", False), ("Calls", True), ("Errors", True), ("Input tok", True),
        ("Output tok", True), ("Cache read", True), ("Cache write", True), ("Avg latency", True), ("Avg tok/s", True),
    ]
    body = [
        "<tr>"
        + td(e(r["provider"]) or '<span class="muted">unknown</span>')
        + td(e(r["model"]) or '<span class="muted">unknown</span>')
        + td(fmt_int(r["calls"]), True)
        + td(f'<span class="err">{fmt_int(r["errors"])}</span>' if r["errors"] else "0", True)
        + td(fmt_int(r["input_tokens"]), True)
        + td(fmt_int(r["output_tokens"]), True)
        + td(fmt_int(r["cache_read_tokens"]), True)
        + td(fmt_int(r["cache_creation_tokens"]), True)
        + td(fmt_secs(r["avg_latency"]), True)
        + td(fmt_rate(r["avg_tps"]), True)
        + "</tr>"
        for r in rows
    ]
    return table(headers, body, empty="No model calls recorded.")


# -------------------------------------------------------------- projects page
def page_projects(store: Store, visible: Optional[Callable[[str], bool]] = None) -> str:
    """The project list. With ``visible``, only projects whose name it accepts are shown or counted."""
    projects = store.project_summaries()
    if visible is not None:
        projects = [p for p in projects if visible(p["name"])]
    rows = []
    for p in projects:
        kind = '<span class="badge">assessment</span>' if p.get("dataset_id") else ""
        link = url("assessments", p["name"]) if p.get("dataset_id") else url("projects", p["name"])
        dates = ""
        if p.get("first_start"):
            dates = f"{e(fmt_time(p['first_start'])[:10])} – {e(fmt_time(p['last_start'])[:10])}"
        rows.append(
            "<tr>"
            + td(f'<a href="{e(link)}">{e(p["name"])}</a> {kind}')
            + td(fmt_int(p["trace_count"]), True)
            + td(fmt_int(p["run_count"]), True)
            + td(f'<span class="err">{fmt_int(p["error_count"])}</span>' if p["error_count"] else "0", True)
            + td(fmt_int(p["input_tokens"]), True)
            + td(fmt_int(p["output_tokens"]), True)
            + td(fmt_int(p["cache_read_tokens"]), True)
            + td(fmt_int(p["cache_creation_tokens"]), True)
            + td(dates)
            + "</tr>"
        )
    headers = [
        ("Project", False), ("Traces", True), ("Runs", True), ("Errors", True), ("Input tok", True),
        ("Output tok", True), ("Cache read", True), ("Cache write", True), ("Date range", False),
    ]
    body = "<h1>Projects</h1>" + table(headers, rows, empty="No projects yet. Trace something first.")
    if visible is None:
        body += "<h2>Usage by provider and model (all projects)</h2>" + model_totals_table(model_totals(store))
    else:
        totals = model_totals_for(store, [p["id"] for p in projects])
        body += "<h2>Usage by provider and model (the projects above)</h2>" + model_totals_table(totals)
    return layout("Projects", body)


# --------------------------------------------------------------- project page
def page_project(
    store: Store, name: str, *, q: str = "", tag: str = "", errors: bool = False, offset: int = 0, limit: int = 100
) -> Optional[str]:
    project = store.query_one("SELECT * FROM projects WHERE name = ?", (name,))
    if project is None:
        return None
    summary = next((p for p in store.project_summaries() if p["id"] == project["id"]), {})
    traces = store.list_traces(project["id"], name=q or None, tag=tag or None, errors_only=errors, limit=limit, offset=offset)
    rows = []
    for t in traces:
        tags = _loads(t.get("tags"), []) or []
        status = '<span class="badge err">error</span>' if t.get("error_count") else (
            '<span class="ok">ok</span>' if t.get("end_time") else '<span class="muted">running</span>'
        )
        rows.append(
            "<tr>"
            + td(f'<a href="{e(url("traces", t["trace_id"]))}">{e(t["name"])}</a>')
            + td(e(fmt_time(t["start_time"])))
            + td(fmt_secs(latency(t)), True)
            + td(fmt_int(t["run_count"]), True)
            + td(fmt_int(t["trace_tokens"]), True)
            + td(status)
            + td(" ".join(f'<span class="badge">{e(x)}</span>' for x in tags))
            + "</tr>"
        )
    form = (
        f'<form class="filters" method="get" action="{e(url("projects", name))}">'
        f'<input type="text" name="q" placeholder="name contains" value="{e(q)}">'
        f'<input type="text" name="tag" placeholder="tag" value="{e(tag)}">'
        f'<label><input type="checkbox" name="errors" value="1"{" checked" if errors else ""}> errors only</label>'
        '<button type="submit">Filter</button></form>'
    )
    tiles = "".join(
        [
            tile("traces", fmt_int(summary.get("trace_count"))),
            tile("runs", fmt_int(summary.get("run_count"))),
            tile("errors", fmt_int(summary.get("error_count"))),
            tile("input tokens", fmt_int(summary.get("input_tokens"))),
            tile("output tokens", fmt_int(summary.get("output_tokens"))),
            tile("cache read", fmt_int(summary.get("cache_read_tokens"))),
            tile("cache write", fmt_int(summary.get("cache_creation_tokens"))),
        ]
    )
    pager = ""
    if offset:
        pager += f'<a href="{e(url("projects", name, q=q, tag=tag, errors="1" if errors else "", offset=max(0, offset - limit)))}">newer</a> '
    if len(traces) == limit:
        pager += f'<a href="{e(url("projects", name, q=q, tag=tag, errors="1" if errors else "", offset=offset + limit))}">older</a>'
    exp_link = f' · <a href="{e(url("projects", name, "map"))}">call map</a>'
    if project.get("dataset_id"):
        exp_link += f' · <a href="{e(url("assessments", name))}">assessment results</a>'
    headers = [("Trace", False), ("Started", False), ("Latency", True), ("Runs", True), ("Tokens", True), ("Status", False), ("Tags", False)]
    body = (
        f"<h1>{e(name)}</h1><p class=\"muted\">project{exp_link}</p><div class=\"tiles\">{tiles}</div>"
        f"<h2>Tokens by provider and model</h2>{model_totals_table(model_totals(store, project['id']))}"
        f"<h2>Traces <span class=\"muted\">(newest first)</span></h2>{form}"
        f"{table(headers, rows, empty='No traces match.')}<p>{pager}</p>"
    )
    return layout(name, body)


# ----------------------------------------------------------------- trace page
def _blocks_html(content: Any) -> str:
    if isinstance(content, str):
        return f"<pre>{e(content)}</pre>"
    if not isinstance(content, list):
        return f"<pre>{pretty(content)}</pre>"
    parts = []
    for block in content:
        if not isinstance(block, dict):
            parts.append(f"<pre>{pretty(block)}</pre>")
            continue
        kind = block.get("type")
        if kind == "text" or (kind is None and "text" in block and len(block) == 1):
            parts.append(f"<pre>{e(block.get('text'))}</pre>")
        elif kind == "thinking":
            parts.append(
                f'<details><summary class="block-label">thinking</summary><pre>{e(block.get("thinking"))}</pre></details>'
            )
        elif kind == "tool_use":
            parts.append(
                f'<div class="block-label">tool call: {e(block.get("name"))} {e(block.get("id") or "")}</div>'
                f"<pre>{pretty(block.get('input'))}</pre>"
            )
        else:
            parts.append(f'<div class="block-label">{e(kind or "block")}</div><pre>{pretty(block)}</pre>')
    return "".join(parts)


def _messages_html(messages: Any) -> str:
    if not isinstance(messages, list):
        return ""
    out = []
    for m in messages:
        if not isinstance(m, dict):
            out.append(f'<div class="msg"><pre>{pretty(m)}</pre></div>')
            continue
        role = str(m.get("role", "message"))
        content = m.get("content")
        extra = {k: v for k, v in m.items() if k not in ("role", "content")}
        body = _blocks_html(content)
        if extra:
            body += f"<pre>{pretty(extra)}</pre>"
        out.append(f'<div class="msg {e(role.lower())}"><div class="role">{e(role)}</div>{body}</div>')
    return "".join(out)


def _io_html(title: str, data: Any) -> str:
    if data in (None, {}, []):
        return f'<h3>{e(title)}</h3><p class="muted">none</p>'
    friendly = ""
    if isinstance(data, dict):
        if isinstance(data.get("messages"), list):
            friendly = _messages_html(data["messages"])
        elif isinstance(data.get("message"), dict):
            friendly = _messages_html([data["message"]])
    if friendly:
        return (
            f"<h3>{e(title)}</h3>{friendly}"
            f'<details><summary class="block-label">raw {e(title.lower())} JSON</summary><pre>{pretty(data)}</pre></details>'
        )
    return f"<h3>{e(title)}</h3><pre>{pretty(data)}</pre>"


def _usage_html(row: dict, metadata: dict) -> str:
    usage = metadata.get("usage")
    tps = tokens_per_second(row, metadata)
    items = [
        ("Provider", e(metadata.get("provider"))),
        ("Model", e(metadata.get("model"))),
        ("Model (base)", e(metadata.get("model_base")) if metadata.get("model_base") != metadata.get("model") else ""),
        ("Latency", fmt_secs(latency(row))),
        ("Tokens/sec", fmt_rate(tps)),
        ("Time to first token", f"{fmt_rate(metadata.get('time_to_first_token_ms'))} ms" if metadata.get("time_to_first_token_ms") is not None else ""),
    ]
    if isinstance(usage, dict):
        details = usage.get("input_token_details") or {}
        items += [
            ("Input tokens", fmt_int(usage.get("input_tokens"))),
            ("Output tokens", fmt_int(usage.get("output_tokens"))),
            ("Total tokens", fmt_int(usage.get("total_tokens"))),
            ("Cache read", fmt_int(details.get("cache_read")) if "cache_read" in details else ""),
            ("Cache write", fmt_int(details.get("cache_creation")) if "cache_creation" in details else ""),
            ("Reasoning tokens", fmt_int((usage.get("output_token_details") or {}).get("reasoning"))),
        ]
    shown = [(k, v) for k, v in items if v]
    if not shown:
        return ""
    return "<dl>" + "".join(f"<dt>{e(k)}</dt><dd>{v}</dd>" for k, v in shown) + "</dl>"


def _events_html(events: list) -> str:
    if not events:
        return ""
    tokens = [ev for ev in events if isinstance(ev, dict) and ev.get("name") == "new_token"]
    others = [ev for ev in events if not (isinstance(ev, dict) and ev.get("name") == "new_token")]
    html_parts = ["<h3>Events</h3>"]
    if tokens:
        first = tokens[0].get("time")
        html_parts.append(f"<p>{fmt_int(len(tokens))} streamed tokens; first at {e(first)}</p>")
        html_parts.append(
            f'<details><summary class="block-label">token events</summary><pre>{pretty(tokens[:500])}</pre></details>'
        )
    if others:
        html_parts.append(f"<pre>{pretty(others)}</pre>")
    return "".join(html_parts)


def _feedback_html(items: list[dict]) -> str:
    if not items:
        return ""
    rows = [
        "<tr>"
        + td(e(f["key"]))
        + td(fmt_score(f["score"]), True)
        + td(e(_loads(f.get("value")) if f.get("value") is not None else ""))
        + td(e(f.get("comment")))
        + td(e(f.get("source_type")))
        + td('<span class="err">error</span>' if f.get("error") else "")
        + "</tr>"
        for f in items
    ]
    return "<h3>Feedback</h3>" + table(
        [("Key", False), ("Score", True), ("Value", False), ("Comment", False), ("Source", False), ("", False)], rows
    )


def run_detail_html(row: dict, feedback: list[dict], attachments: list[dict], *, links: bool = False) -> str:
    """One run's details. With ``links`` it also points to the page listing every call of the same component."""
    extra = _loads(row.get("extra"), {}) or {}
    metadata = extra.get("metadata") or {}
    tags = _loads(row.get("tags"), []) or []
    parts = ['<div class="detail">']
    parts.append(
        "<dl>"
        f"<dt>Run id</dt><dd>{e(row['id'])}</dd>"
        f"<dt>Type</dt><dd>{e(row.get('kind'))}</dd>"
        f"<dt>Started</dt><dd>{e(fmt_time(row.get('start_time')))}</dd>"
        f"<dt>Ended</dt><dd>{e(fmt_time(row.get('end_time'))) or '<span class=muted>not ended</span>'}</dd>"
        + (f"<dt>Example</dt><dd>{e(row.get('example_id'))}</dd>" if row.get("example_id") else "")
        + (
            f'<dt>Component</dt><dd><a href="{e(url("projects", row["project"], "components", row["name"]))}">'
            f"every call of {e(row['name'])}</a></dd>"
            if links and row.get("project") and row.get("name")
            else ""
        )
        + (f"<dt>Tags</dt><dd>{' '.join(f'<span class=badge>{e(t)}</span>' for t in tags)}</dd>" if tags else "")
        + "</dl>"
    )
    parts.append(_usage_html(row, metadata))
    if row.get("error"):
        parts.append(f'<h3 class="err">Error</h3><pre>{e(row["error"])}</pre>')
    parts.append(_io_html("Inputs", _loads(row.get("inputs"), {})))
    parts.append(_io_html("Outputs", _loads(row.get("outputs"))))
    parts.append(_events_html(_loads(row.get("events"), []) or []))
    parts.append(_feedback_html(feedback))
    if attachments:
        parts.append(
            "<h3>Attachments</h3><ul>"
            + "".join(f"<li>{e(a['name'])} <span class=muted>{e(a['mime_type'])}, {fmt_int(a['size'])} bytes</span></li>" for a in attachments)
            + "</ul>"
        )
    shown_md = {k: v for k, v in metadata.items() if k != "usage"}
    parts.append(f"<h3>Metadata</h3><pre>{pretty(shown_md)}</pre>")
    if extra.get("runtime"):
        parts.append(f'<details><summary class="block-label">runtime</summary><pre>{pretty(extra["runtime"])}</pre></details>')
    if extra.get("source"):  # set by a collector: which host and certificate sent this run
        parts.append(f'<details><summary class="block-label">source</summary><pre>{pretty(extra["source"])}</pre></details>')
    parts.append("</div>")
    return "".join(parts)


def page_trace(store: Store, trace_id: str, *, static: bool = False) -> Optional[str]:
    runs = store.trace_runs(trace_id)
    if not runs:
        return None
    ids = [r["id"] for r in runs]
    feedback: dict[str, list] = {}
    for f in store.feedback_for_runs(ids):
        feedback.setdefault(f["run_id"], []).append(f)
    attachments: dict[str, list] = {}
    for a in store.attachments_for_runs(ids):
        attachments.setdefault(a["run_id"], []).append(a)

    starts = [parse_ts(r["start_time"]) for r in runs if r.get("start_time")]
    ends = [parse_ts(r["end_time"]) or parse_ts(r["start_time"]) for r in runs]
    t0 = min(starts)
    t1 = max([x for x in ends if x] + starts)
    span = max((t1 - t0).total_seconds(), 1e-6)

    by_id = {r["id"]: r for r in runs}
    children: dict[Optional[str], list] = {}
    for r in runs:  # already in order_key, so children stay in execution order
        parent = r.get("parent_id") if r.get("parent_id") in by_id else None
        children.setdefault(parent, []).append(r)

    def node(r: dict, depth: int) -> str:
        start = parse_ts(r["start_time"]) or t0
        end = parse_ts(r["end_time"]) or t1
        left = (start - t0).total_seconds() / span * 100
        width = max((end - start).total_seconds() / span * 100, 0.3)
        cls = "err" if r.get("error") else ("llm" if r.get("kind") == "llm" else "")
        extra = _loads(r.get("extra"), {}) or {}
        md = extra.get("metadata") or {}
        badges = f'<span class="badge {"llm" if r.get("kind") == "llm" else ""}">{e(r.get("kind"))}</span>'
        if r.get("error"):
            badges += '<span class="badge err">error</span>'
        model = ""
        if md.get("model") or md.get("provider"):
            model = f' <span class="muted">{e(md.get("provider"))} {e(md.get("model"))}</span>'
        tokens = f' <span class="muted">{fmt_int(r.get("total_tokens"))} tok</span>' if r.get("total_tokens") else ""
        summary = (
            f'<summary><span class="name">{badges}{e(r.get("name"))}{model}{tokens}</span>'
            f'<span class="timeline"><span class="{cls}" style="left:{left:.3f}%;width:{min(width, 100 - left):.3f}%"></span></span>'
            f'<span class="num muted">{fmt_secs(latency(r))}</span></summary>'
        )
        # The tree stays expanded so the whole trace reads at a glance; each run's
        # inputs, outputs and metadata sit in their own panel, closed by default
        # (open for a run that failed, so the error is visible straight away).
        detail_open = " open" if r.get("error") and not any(
            c.get("error") for c in children.get(r["id"], [])
        ) else ""
        inner = (
            f'<details class="run-detail"{detail_open}><summary class="block-label">inputs, outputs and details</summary>'
            + run_detail_html(r, feedback.get(r["id"], []), attachments.get(r["id"], []), links=not static)
            + "</details>"
        )
        inner += "".join(node(c, depth + 1) for c in children.get(r["id"], []))
        open_attr = " open"
        return f'<details id="run-{e(r["id"])}"{open_attr}>{summary}{inner}</details>'

    roots = children.get(None, [])
    root = roots[0] if roots else runs[0]
    project = root.get("project") or ""
    project_link = (
        e(project) if static or not project else f'<a href="{e(url("projects", project))}">{e(project)}</a>'
    )
    export_link = "" if static else f' · <a href="{e(url("export", trace_id))}">download as HTML</a>'
    errors = sum(1 for r in runs if r.get("error"))
    total_tokens = sum(r.get("total_tokens") or 0 for r in runs if r.get("kind") == "llm")
    tiles = "".join(
        [
            tile("runs", fmt_int(len(runs))),
            tile("errors", fmt_int(errors)),
            tile("duration", fmt_secs((t1 - t0).total_seconds())),
            tile("llm tokens", fmt_int(total_tokens)),
        ]
    )
    body = (
        f"<h1>{e(root.get('name'))}</h1>"
        f'<p class="muted">trace {e(trace_id)} · project {project_link} · started {e(fmt_time(root.get("start_time")))}{export_link}</p>'
        f'<div class="tiles">{tiles}</div><div class="tree">{"".join(node(r, 0) for r in roots)}</div>'
    )
    return layout(f"Trace {root.get('name')}", body, nav=not static)


# -------------------------------------------------------- datasets & assessments
def page_datasets(store: Store) -> str:
    rows = [
        "<tr>"
        + td(f'<a href="{e(url("datasets", d["id"]))}">{e(d["name"])}</a>')
        + td(e(d.get("description")))
        + td(fmt_int(d["example_count"]), True)
        + td(fmt_int(d["assessment_count"]), True)
        + td(e(fmt_time(d.get("created_at"))))
        + "</tr>"
        for d in store.dataset_summaries()
    ]
    headers = [("Dataset", False), ("Description", False), ("Examples", True), ("Assessments", True), ("Created", False)]
    return layout("Datasets", "<h1>Datasets</h1>" + table(headers, rows, empty="No datasets yet."))


def _scores_cell(scores: list[dict]) -> str:
    parts = []
    for s in scores:
        label = e(s["key"]) + (" (summary)" if s["level"] == "summary" else "")
        value = fmt_score(s["avg_score"]) if s["avg_score"] is not None else f"{fmt_int(s['n'])} values"
        err = f' <span class="err">{fmt_int(s["n_errors"])} errors</span>' if s.get("n_errors") else ""
        parts.append(f"{label}: <b>{value}</b>{err}")
    return "<br>".join(parts)


def page_dataset(store: Store, dataset_id: str) -> Optional[str]:
    dataset = store.query_one("SELECT * FROM datasets WHERE id = ?", (dataset_id,))
    if dataset is None:
        return None
    assessments = store.query(
        "SELECT p.*, (SELECT COUNT(*) FROM runs r WHERE r.project_id = p.id AND r.example_id IS NOT NULL) AS n_runs "
        "FROM projects p WHERE p.dataset_id = ? ORDER BY p.start_time DESC",
        (dataset_id,),
    )
    exp_rows = [
        "<tr>"
        + td(f'<a href="{e(url("assessments", x["name"]))}">{e(x["name"])}</a>')
        + td(e(fmt_time(x.get("start_time"))))
        + td(fmt_int(x["n_runs"]), True)
        + td(_scores_cell(store.assessment_scores(x["id"])))
        + "</tr>"
        for x in assessments
    ]
    examples = store.query("SELECT * FROM examples WHERE dataset_id = ? ORDER BY created_at LIMIT 500", (dataset_id,))
    ex_rows = [
        "<tr>"
        + td(f"<pre>{pretty(_loads(x.get('inputs'), {}))}</pre>")
        + td(f"<pre>{pretty(_loads(x.get('outputs')))}</pre>")
        + td(f"<pre>{pretty(_loads(x.get('metadata'), {}))}</pre>")
        + "</tr>"
        for x in examples
    ]
    body = (
        f"<h1>{e(dataset['name'])}</h1><p class=\"muted\">{e(dataset.get('description'))}</p>"
        "<h2>Assessments</h2>"
        + table([("Assessment", False), ("Started", False), ("Runs", True), ("Scores (mean)", False)], exp_rows, empty="No assessments yet.")
        + f"<h2>Examples <span class=\"muted\">({fmt_int(len(examples))} shown)</span></h2>"
        + table([("Inputs", False), ("Reference outputs", False), ("Metadata", False)], ex_rows, empty="No examples.")
    )
    return layout(dataset["name"], body)


def page_assessment(store: Store, name: str) -> Optional[str]:
    project = store.query_one("SELECT * FROM projects WHERE name = ?", (name,))
    if project is None:
        return None
    scores = store.assessment_scores(project["id"])
    rows_data = store.assessment_rows(project["id"])
    feedback: dict[str, list] = {}
    for f in store.feedback_for_runs([r["id"] for r in rows_data]):
        feedback.setdefault(f["run_id"], []).append(f)
    keys = sorted({f["key"] for items in feedback.values() for f in items})
    rows = []
    for r in rows_data:
        by_key = {f["key"]: f for f in feedback.get(r["id"], [])}
        cells = []
        for k in keys:
            f = by_key.get(k)
            if f is None:
                cells.append(td(""))
            elif f.get("error"):
                cells.append(td(f'<span class="err" title="{e(f.get("comment"))}">error</span>'))
            else:
                shown = fmt_score(f["score"]) if f["score"] is not None else e(_loads(f.get("value")))
                cells.append(td(shown, True))
        rows.append(
            "<tr>"
            + td(f"<pre>{pretty(_loads(r.get('example_inputs'), {}))}</pre>")
            + td(f"<pre>{pretty(_loads(r.get('outputs')))}</pre>" + (f'<div class="err">{e((r.get("error") or "").splitlines()[0])}</div>' if r.get("error") else ""))
            + td(f"<pre>{pretty(_loads(r.get('example_outputs')))}</pre>")
            + "".join(cells)
            + td(fmt_secs(latency(r)), True)
            + td(f'<a href="{e(url("traces", r["trace_id"]))}">trace</a>')
            + "</tr>"
        )
    dataset_link = (
        f'<a href="{e(url("datasets", project["dataset_id"]))}">dataset</a>' if project.get("dataset_id") else ""
    )
    metadata = _loads(project.get("metadata"), {}) or {}
    headers = [("Inputs", False), ("Outputs", False), ("Reference", False)] + [(k, True) for k in keys] + [("Latency", True), ("", False)]
    body = (
        f"<h1>{e(name)}</h1><p class=\"muted\">assessment · {dataset_link} · "
        f'<a href="{e(url("projects", name))}">all traces</a></p>'
        f"<h2>Scores</h2><p>{_scores_cell(scores) or '<span class=muted>no feedback</span>'}</p>"
        f"<h2>Tokens by provider and model</h2>{model_totals_table(model_totals(store, project['id']))}"
        f"<h2>Rows</h2>{table(headers, rows, empty='No runs linked to examples.')}"
        f'<details><summary class="block-label">assessment metadata</summary><pre>{pretty(metadata)}</pre></details>'
    )
    return layout(name, body)


def page_not_found(what: str) -> str:
    return layout("Not found", f"<h1>Not found</h1><p>{e(what)}</p>")


__all__ = [
    "e",
    "like_pattern",
    "page_dataset",
    "page_datasets",
    "page_assessment",
    "page_not_found",
    "page_project",
    "page_projects",
    "page_trace",
]

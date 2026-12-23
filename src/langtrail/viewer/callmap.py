# Copyright 2026 Chris Lindeman
# SPDX-License-Identifier: Apache-2.0

"""The call map and the component pages: how the parts of an application fit together.

A trace shows one request. These pages show the shape that many requests have
in common:

- the **call map** of a project: which component calls which, how often, how
  long each takes, how many fail and how many tokens each uses, and
- a **component page**: one component's recent calls as a table of what went
  in and what came out.

A component is simply a run name: the function ``@record`` wrapped, a
``step(...)``, a wrapped model client, a LangChain node. Nothing extra has to
be recorded for these pages; they are computed from the runs already stored,
by following each run's parent.

Like the rest of the viewer they are plain HTML with inline styles: no script
is needed and nothing loads from the network. The diagram is inline SVG.
"""

from __future__ import annotations

import json
import math
import statistics
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

from langtrail.store import Store, like_pattern
from langtrail.viewer import render
from langtrail.viewer.render import e, fmt_int, fmt_secs, fmt_time, td, tile, url

DEFAULT_TRACES = 500  # the map is built from this many of a project's most recent traces
MAX_TRACES = 5000
MAX_DEPTH = 12  # calls nested deeper than this are counted but not given their own row
MAX_POSITIONS = 400  # rows in the call tree
MAX_DRAWN = 40  # components in the diagram; beyond this only the tables are shown
MAX_LAYERS = 10  # columns in the diagram
PREVIEW = 600  # characters of an input or output shown before "show all"
FULL = 20_000  # and the most that "show all" holds; the trace page has the rest

STYLE = """
.callmap{overflow:auto;background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:8px;margin:8px 0}
.callmap svg{display:block}
.callmap text{fill:var(--fg)}
.callmap .box{fill:var(--panel);stroke:var(--line)}
.callmap a:hover .box{stroke:var(--accent)}
.callmap .edge{fill:none;stroke:var(--muted);opacity:.75}
.callmap .edge.back{stroke-dasharray:4 3}
.callmap .tip{fill:var(--muted)}
.share{display:block;position:relative;height:8px;min-width:90px;background:var(--code);border-radius:3px;margin-top:6px}
.share span{position:absolute;left:0;top:0;bottom:0;background:var(--bar);border-radius:3px;min-width:2px}
.share span.llm{background:var(--bar-llm)}
.chips{margin:4px 0 10px}
.chips a,.chips span.chip{display:inline-block;border:1px solid var(--line);border-radius:9px;padding:1px 8px;margin:2px 4px 2px 0;text-decoration:none;font-size:12px}
table.calls td.io{width:33%}
table.calls td.nw{white-space:nowrap}
table.calls pre{max-height:220px;margin:0 0 2px}
"""


# --------------------------------------------------------------- aggregation
@dataclass
class Stats:
    calls: int = 0
    errors: int = 0
    tokens: int = 0  # model tokens used by these calls and by everything they called
    seconds: float = 0.0  # total time of the calls that finished
    durations: list[float] = field(default_factory=list)

    def add(self, failed: bool, tokens: int, duration: Optional[float]) -> None:
        self.calls += 1
        self.errors += 1 if failed else 0
        self.tokens += tokens
        if duration is not None:
            self.seconds += duration
            self.durations.append(duration)

    @property
    def median(self) -> Optional[float]:
        return statistics.median(self.durations) if self.durations else None


@dataclass
class Position(Stats):
    """One row of the call tree: a component as reached through one chain of callers."""

    name: str = ""
    kind: str = ""
    depth: int = 0
    caller: Optional[str] = None
    children: dict[str, "Position"] = field(default_factory=dict)


@dataclass
class Component(Stats):
    """Every call to one run name, wherever it was called from."""

    name: str = ""
    kinds: Counter = field(default_factory=Counter)
    callers: Counter = field(default_factory=Counter)  # caller name -> calls; None counts entry points
    callees: Counter = field(default_factory=Counter)

    @property
    def kind(self) -> str:
        return self.kinds.most_common(1)[0][0] if self.kinds else ""


@dataclass
class CallMap:
    traces: int = 0  # traces the map was built from
    total_traces: int = 0  # traces the project has
    runs: int = 0
    first: Optional[str] = None  # start of the oldest trace used
    last: Optional[str] = None
    roots: dict[str, Position] = field(default_factory=dict)
    components: dict[str, Component] = field(default_factory=dict)
    positions: int = 0
    truncated: bool = False  # some calls are counted in the components but have no row in the tree
    root_seconds: float = 0.0

    def tree(self) -> Iterable[Position]:
        """Every row of the call tree, callers before the components they call."""
        stack = sorted(self.roots.values(), key=lambda p: p.calls)
        while stack:
            position = stack.pop()
            yield position
            stack.extend(reversed(list(position.children.values())))


def _duration(row: dict) -> Optional[float]:
    start, end = render.parse_ts(row["start_time"]), render.parse_ts(row["end_time"])
    if start is None or end is None:
        return None
    return max(0.0, (end - start).total_seconds())


def _add_trace(cm: CallMap, runs: list[dict]) -> None:
    by_id = {r["id"]: r for r in runs}
    children: dict[str, list[dict]] = {}
    roots = []
    for r in runs:  # in execution order, so callees keep the order they were called in
        parent = r["parent_id"]
        if parent in by_id and parent != r["id"]:
            children.setdefault(parent, []).append(r)
        else:
            roots.append(r)  # no caller, or one that was not recorded here (another process, another project)

    # Tokens under each run: its own if it is a model call, plus its callees'.
    # No recursion, so a very deep trace cannot overflow the stack.
    order, seen, stack = [], set(), list(reversed(roots))
    while stack:
        r = stack.pop()
        if r["id"] in seen:
            continue
        seen.add(r["id"])
        order.append(r)
        stack.extend(reversed(children.get(r["id"], ())))
    under: dict[str, int] = {}
    for r in reversed(order):  # every callee comes before its caller
        own = (r["total_tokens"] or 0) if r["kind"] == "llm" else 0
        under[r["id"]] = own + sum(under.get(c["id"], 0) for c in children.get(r["id"], ()))

    todo: list[tuple[dict, Optional[Position], Optional[str], int, bool]] = [
        (r, None, None, 0, True) for r in reversed(roots)
    ]
    while todo:
        r, parent_position, caller, depth, in_tree = todo.pop()
        name = r["name"] or "(unnamed)"
        kind = r["kind"] or ""
        failed, tokens, duration = bool(r["failed"]), under.get(r["id"], 0), _duration(r)
        cm.runs += 1

        component = cm.components.get(name)
        if component is None:
            component = cm.components[name] = Component(name=name)
        component.add(failed, tokens, duration)
        component.kinds[kind] += 1
        component.callers[caller] += 1
        if caller is not None:
            cm.components[caller].callees[name] += 1
        else:
            cm.root_seconds += duration or 0.0

        position = None
        if in_tree and depth < MAX_DEPTH:
            siblings = cm.roots if parent_position is None else parent_position.children
            position = siblings.get(name)
            if position is None and cm.positions < MAX_POSITIONS:
                position = siblings[name] = Position(name=name, kind=kind, depth=depth, caller=caller)
                cm.positions += 1
            if position is not None:
                position.add(failed, tokens, duration)
        if position is None:
            cm.truncated = True
        for child in reversed(children.get(r["id"], ())):
            todo.append((child, position, name, depth + 1, position is not None))


def build(store: Store, project_id: str, traces: int = DEFAULT_TRACES) -> CallMap:
    """Aggregate a project's most recent ``traces`` traces into a call map."""
    traces = max(1, min(int(traces), MAX_TRACES))
    cm = CallMap()
    total = store.query_one("SELECT COUNT(DISTINCT trace_id) AS n FROM runs WHERE project_id = ?", (project_id,))
    cm.total_traces = int(total["n"]) if total else 0
    recent = store.query(
        "SELECT trace_id, MIN(start_time) AS started FROM runs WHERE project_id = ? "
        "GROUP BY trace_id ORDER BY started DESC LIMIT ?",
        (project_id, traces),
    )
    if not recent:
        return cm
    cm.traces, cm.last, cm.first = len(recent), recent[0]["started"], recent[-1]["started"]
    ids = [row["trace_id"] for row in recent]
    for i in range(0, len(ids), 400):
        chunk = ids[i : i + 400]
        rows = store.query(
            "SELECT id, parent_id, trace_id, name, kind, error IS NOT NULL AS failed, start_time, end_time, total_tokens "
            f"FROM runs WHERE project_id = ? AND trace_id IN ({','.join('?' for _ in chunk)}) ORDER BY order_key",
            [project_id, *chunk],
        )
        by_trace: dict[str, list[dict]] = {}
        for row in rows:
            by_trace.setdefault(row["trace_id"], []).append(row)
        for trace_id in chunk:  # newest first, so the tree's row order follows the latest behaviour
            if trace_id in by_trace:
                _add_trace(cm, by_trace[trace_id])
    return cm


# ------------------------------------------------------------------ helpers
def _kind_badge(kind: str) -> str:
    return f'<span class="badge {"llm" if kind == "llm" else ""}">{e(kind)}</span>' if kind else ""


def _errors(stats: Stats) -> str:
    if not stats.errors:
        return '<span class="muted">0</span>'
    return f'<span class="err">{fmt_int(stats.errors)} ({stats.errors / stats.calls:.0%})</span>'


def _per_call(stats: Stats) -> str:
    return fmt_int(round(stats.tokens / stats.calls)) if stats.tokens and stats.calls else ""


def _component_url(project: str, name: str, **query: Any) -> str:
    return url("projects", project, "components", name, **query)


def _window_note(cm: CallMap) -> str:
    if cm.traces < cm.total_traces:
        which = f"the latest {fmt_int(cm.traces)} of {fmt_int(cm.total_traces)} traces"
    else:
        which = f"all {fmt_int(cm.traces)} traces" if cm.traces != 1 else "the one trace recorded"
    return f"{which} ({fmt_int(cm.runs)} runs), {e(fmt_time(cm.first))} to {e(fmt_time(cm.last))}"


# ------------------------------------------------------------------ diagram
def _short(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _columns(cm: CallMap) -> Optional[tuple[list[list[tuple]], dict[tuple, list[tuple]], set[tuple]]]:
    """Arrange the components in columns so that every call points to the right.

    Returns the columns, the route of each call (through a waypoint in every
    column it has to cross) and the calls that point back to an earlier column
    because the components call each other in a loop. ``None`` if it would not
    fit.
    """
    names = list(cm.components)  # first-seen order, which is the order things were called in
    callees: dict[str, list[str]] = {name: [] for name in names}
    for name in names:
        for caller in cm.components[name].callers:
            if caller is not None and caller != name:
                callees[caller].append(name)

    # A depth-first walk from the entry points. A call to something we are still
    # inside closes a loop: it is set aside so the rest can be ordered.
    state: dict[str, int] = {}
    loops: set[tuple] = set()
    finished: list[str] = []
    entries = [name for name in names if cm.components[name].callers.get(None)]
    for start in [*entries, *names]:
        if start in state:
            continue
        state[start] = 1
        walk = [(start, iter(callees[start]))]
        while walk:
            node, rest = walk[-1]
            for callee in rest:
                if state.get(callee) == 1:
                    loops.add((node, callee))
                elif callee not in state:
                    state[callee] = 1
                    walk.append((callee, iter(callees[callee])))
                    break
            else:
                state[node] = 2
                finished.append(node)
                walk.pop()
    column: dict[str, int] = {}
    for caller in reversed(finished):  # every caller before what it calls
        column.setdefault(caller, 0)
        for callee in callees[caller]:
            if (caller, callee) not in loops:
                column[callee] = max(column.get(callee, 0), column[caller] + 1)
    count = max(column.values()) + 1
    if count > MAX_LAYERS:
        return None

    columns: list[list[tuple]] = [[] for _ in range(count)]
    for name in names:
        columns[column[name]].append(("box", name))
    routes: dict[tuple, list[tuple]] = {}
    for caller in names:
        for callee in callees[caller]:
            if (caller, callee) in loops:
                continue
            route: list[tuple] = [("box", caller)]
            for between in range(column[caller] + 1, column[callee]):
                waypoint = ("way", caller, callee, between)
                columns[between].append(waypoint)
                route.append(waypoint)
            route.append(("box", callee))
            routes[(caller, callee)] = route
    return columns, routes, loops


def diagram(cm: CallMap, project: str) -> str:
    """The components as boxes and the calls between them as arrows; empty when there are too many to draw."""
    if not cm.components or len(cm.components) > MAX_DRAWN:
        return ""
    arranged = _columns(cm)
    if arranged is None:
        return ""
    columns, routes, loops = arranged
    box_w, box_h, way_h, gap_x, gap_y, pad = 190, 46, 10, 80, 14, 10

    def tall(item: tuple) -> int:
        return box_h if item[0] == "box" else way_h

    middle: dict[tuple, float] = {}  # each item's vertical centre, measured from the centre line of the picture

    def place(items: list[tuple]) -> float:
        height = sum(tall(i) for i in items) + gap_y * (len(items) - 1)
        y = -height / 2
        for item in items:
            middle[item] = y + tall(item) / 2
            y += tall(item) + gap_y
        return height

    before: dict[tuple, list[tuple]] = {}
    after: dict[tuple, list[tuple]] = {}
    for route in routes.values():
        for a, b in zip(route, route[1:], strict=False):
            after.setdefault(a, []).append(b)
            before.setdefault(b, []).append(a)
    for items in columns:
        place(items)
    # Keep lines short and uncrossed: put each item level with what it connects
    # to, sweeping left to right, then right to left, twice.
    for sweep in range(4):
        neighbours, order = (before, range(1, len(columns))) if sweep % 2 == 0 else (after, range(len(columns) - 2, -1, -1))
        for index in order:
            items = columns[index]

            def level(item: tuple, neighbours: dict = neighbours) -> float:
                near = [middle[n] for n in neighbours.get(item, ())]
                return sum(near) / len(near) if near else middle[item]

            items.sort(key=level)
            place(items)

    loop_room = 22 if loops else 0
    height = max(place(items) for items in columns) + pad * 2 + loop_room
    width = pad * 2 + len(columns) * box_w + (len(columns) - 1) * gap_x
    centre = loop_room + (height - loop_room) / 2
    where = {item: index for index, items in enumerate(columns) for item in items}

    def left(item: tuple) -> float:
        return pad + where[item] * (box_w + gap_x)

    def mid(item: tuple) -> float:
        return centre + middle[item]

    busiest = max((n for c in cm.components.values() for caller, n in c.callers.items() if caller is not None), default=1)

    def stroke(calls: int) -> str:
        return f"{1 + 2.2 * math.log1p(calls) / math.log1p(busiest):.2f}"

    parts = [
        f'<svg width="{width}" height="{height:.0f}" viewBox="0 0 {width} {height:.0f}" '
        'role="img" aria-label="Which component calls which">'
        '<defs><marker id="tip" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="9" markerHeight="9" '
        'markerUnits="userSpaceOnUse" orient="auto"><path class="tip" d="M0 1 L10 5 L0 9 z"/></marker></defs>'
    ]
    for (caller, callee), route in routes.items():
        calls = cm.components[callee].callers[caller]
        x, y = left(route[0]) + box_w, mid(route[0])
        path = f"M{x:.1f} {y:.1f}"
        for item in route[1:]:
            x2, y2 = left(item), mid(item)
            if item[0] == "box":
                x2 -= 1  # the arrow's point just touches the box
            bend = (x2 - x) / 2
            path += f" C{x + bend:.1f} {y:.1f} {x2 - bend:.1f} {y2:.1f} {x2:.1f} {y2:.1f}"
            if item[0] == "way":  # straight across a column this call only passes through
                x2 += box_w
                path += f" L{x2:.1f} {y2:.1f}"
            x, y = x2, y2
        parts.append(
            f'<path class="edge" d="{path}" stroke-width="{stroke(calls)}" marker-end="url(#tip)">'
            f"<title>{e(caller)} calls {e(callee)}: {fmt_int(calls)} calls</title></path>"
        )
    for caller, callee in loops:  # calls that go back to an earlier column: dashed, over the top
        calls = cm.components[callee].callers[caller]
        a, b = ("box", caller), ("box", callee)
        x1, y1 = left(a) + box_w / 2, mid(a) - box_h / 2
        x2, y2 = left(b) + box_w / 2, mid(b) - box_h / 2 - 1
        over = min(y1, y2) - loop_room * 1.6
        parts.append(
            f'<path class="edge back" d="M{x1:.1f} {y1:.1f} C{x1:.1f} {over:.1f} {x2:.1f} {over:.1f} {x2:.1f} {y2:.1f}" '
            f'stroke-width="{stroke(calls)}" marker-end="url(#tip)">'
            f"<title>{e(caller)} calls back to {e(callee)}: {fmt_int(calls)} calls</title></path>"
        )
    for c in cm.components.values():
        item = ("box", c.name)
        x, y = left(item), mid(item) - box_h / 2
        stripe = "var(--bar-llm)" if c.kind == "llm" else "var(--bar)"
        again = " ↻" if c.callers.get(c.name) else ""
        line = f"{fmt_int(c.calls)} call{'s' if c.calls != 1 else ''}"
        if c.median is not None:
            line += f" · {fmt_secs(c.median)}"
        failed = f'<tspan style="fill:var(--err)"> · {fmt_int(c.errors)} failed</tspan>' if c.errors else ""
        parts.append(
            f'<a href="{e(_component_url(project, c.name))}"><title>{e(c.name)} ({e(c.kind)})</title>'
            f'<rect class="box" x="{x:.1f}" y="{y:.1f}" width="{box_w}" height="{box_h}" rx="6"/>'
            f'<rect x="{x:.1f}" y="{y:.1f}" width="4" height="{box_h}" rx="2" style="fill:{stripe}"/>'
            f'<text x="{x + 14:.1f}" y="{y + 19:.1f}" font-size="13" font-weight="600">{e(_short(c.name, 21))}{again}</text>'
            f'<text x="{x + box_w - 8:.1f}" y="{y + 19:.1f}" font-size="10" text-anchor="end" style="fill:var(--muted)">{e(_short(c.kind, 9))}</text>'
            f'<text x="{x + 14:.1f}" y="{y + 36:.1f}" font-size="11" style="fill:var(--muted)">{e(line)}{failed}</text></a>'
        )
    parts.append("</svg>")
    return f'<div class="callmap">{"".join(parts)}</div>'


# ----------------------------------------------------------------- map page
def page_map(store: Store, name: str, *, traces: int = DEFAULT_TRACES) -> Optional[str]:
    project = store.query_one("SELECT * FROM projects WHERE name = ?", (name,))
    if project is None:
        return None
    cm = build(store, project["id"], traces)
    head = (
        f'<h1>{e(name)}: call map</h1><p class="muted">project <a href="{e(url("projects", name))}">{e(name)}</a> · '
        "which component calls which, and what each costs</p>"
    )
    if not cm.runs:
        return render.layout(f"{name} call map", f"<style>{STYLE}</style>{head}<p class=\"muted\">Nothing recorded yet.</p>")

    rows = []
    for p in cm.tree():
        link = _component_url(name, p.name, caller=p.caller) if p.caller else _component_url(name, p.name)
        share = min(100.0, p.seconds / cm.root_seconds * 100) if cm.root_seconds else 0.0
        bar = f'<span class="share"><span class="{"llm" if p.kind == "llm" else ""}" style="width:{share:.1f}%"></span></span>'
        rows.append(
            "<tr>"
            f'<td style="padding-left:{9 + p.depth * 20}px">{_kind_badge(p.kind)}<a href="{e(link)}">{e(p.name)}</a></td>'
            + td(fmt_int(p.calls), True)
            + td(_errors(p), True)
            + td(fmt_secs(p.median), True)
            + td(bar)
            + td(fmt_int(p.tokens) if p.tokens else "", True)
            + td(_per_call(p), True)
            + "</tr>"
        )
    tree_headers = [("Component", False), ("Calls", True), ("Failed", True), ("Median time", True),
                    ("Share of time", False), ("Tokens", True), ("Per call", True)]

    flat = []
    for c in sorted(cm.components.values(), key=lambda c: (-c.calls, c.name)):
        callers = ", ".join(
            f'<a href="{e(_component_url(name, c.name, caller=who))}">{e(who)}</a> <span class="muted">{fmt_int(n)}</span>'
            if who is not None
            else f'<a href="{e(_component_url(name, c.name, entry="1"))}">entry point</a> <span class="muted">{fmt_int(n)}</span>'
            for who, n in c.callers.most_common()
        )
        callees = ", ".join(
            f'<a href="{e(_component_url(name, who, caller=c.name))}">{e(who)}</a> <span class="muted">{fmt_int(n)}</span>'
            for who, n in c.callees.most_common()
        )
        flat.append(
            "<tr>"
            + td(f'{_kind_badge(c.kind)}<a href="{e(_component_url(name, c.name))}">{e(c.name)}</a>')
            + td(fmt_int(c.calls), True)
            + td(_errors(c), True)
            + td(fmt_secs(c.median), True)
            + td(_per_call(c), True)
            + td(callers)
            + td(callees or '<span class="muted">nothing</span>')
            + "</tr>"
        )
    flat_headers = [("Component", False), ("Calls", True), ("Failed", True), ("Median time", True),
                    ("Tokens per call", True), ("Called by", False), ("It calls", False)]

    drawn = diagram(cm, name)
    picture = drawn or (
        '<p class="muted">There are too many components to draw as a diagram; the tables below have all of them.</p>'
    )
    cut = (
        '<p class="muted">Some calls are nested too deeply, or in too many different ways, to each get a row here. '
        "They are all counted in the component table below.</p>"
        if cm.truncated
        else ""
    )
    more = ""
    if cm.traces < cm.total_traces and cm.traces < MAX_TRACES:
        wider = min(MAX_TRACES, max(cm.traces * 4, DEFAULT_TRACES))
        more = f' · <a href="{e(url("projects", name, "map", traces=wider))}">use the latest {fmt_int(wider)}</a>'
    tiles = "".join(
        [
            tile("traces used", fmt_int(cm.traces)),
            tile("components", fmt_int(len(cm.components))),
            tile("calls", fmt_int(cm.runs)),
            tile("failed calls", fmt_int(sum(c.errors for c in cm.components.values()))),
        ]
    )
    body = (
        f"<style>{STYLE}</style>{head}"
        f'<p class="muted">Built from {_window_note(cm)}{more}.</p><div class="tiles">{tiles}</div>'
        f"{picture}"
        '<h2>Call tree <span class="muted">(each component under whatever calls it)</span></h2>'
        '<p class="muted">Time and tokens include everything a component calls. '
        "Select a row to see what was passed in and what came back at that point.</p>"
        f"{render.table(tree_headers, rows)}{cut}"
        f'<h2>Components <span class="muted">(every call, wherever it came from)</span></h2>{render.table(flat_headers, flat)}'
    )
    return render.layout(f"{name} call map", body)


# ----------------------------------------------------------- component page
def _clip_html(shown: str, cls: str = "") -> str:
    """Text short enough to read down a column, with the rest one click away."""
    attr = f' class="{cls}"' if cls else ""
    if len(shown) <= PREVIEW:
        return f"<pre{attr}>{e(shown)}</pre>"
    cut = (
        f'<p class="muted">The first {fmt_int(FULL)} characters; the trace has all of it.</p>' if len(shown) > FULL else ""
    )
    return (
        f"<pre{attr}>{e(shown[:PREVIEW])}…</pre>"
        f'<details><summary class="block-label">all {fmt_int(len(shown))} characters</summary>'
        f"<pre{attr}>{e(shown[:FULL])}</pre>{cut}</details>"
    )


def _is_empty(text: Optional[str]) -> bool:
    return text is None or render._loads(text, text) in ({}, [], "")


def _value_html(text: Optional[str]) -> str:
    """A stored input or output as the component page shows it."""
    if text is None:
        return '<span class="muted">none</span>'
    value = render._loads(text, text)
    if value in ({}, [], ""):
        return '<span class="muted">empty</span>'
    if isinstance(value, str):
        return _clip_html(value)
    shown = json.dumps(value, ensure_ascii=False, default=str)
    if len(shown) > 90:
        shown = json.dumps(value, indent=2, ensure_ascii=False, default=str)
    return _clip_html(shown)


def component_calls(
    store: Store,
    project_id: str,
    component: str,
    *,
    caller: str = "",
    entry: bool = False,
    q: str = "",
    errors: bool = False,
    limit: int = 50,
    offset: int = 0,
) -> list[dict]:
    """A component's calls, newest first, each with the name of what called it."""
    where = ["r.project_id = ?", "r.name = ?"]
    params: list[Any] = [project_id, component]
    if errors:
        where.append("r.error IS NOT NULL")
    if entry:
        where.append("p.id IS NULL")
    elif caller:
        where.append("p.name = ?")
        params.append(caller)
    if q:
        # Inputs and outputs are stored as JSON text, so look for the text as JSON would write it.
        as_json = json.dumps(q, ensure_ascii=False)[1:-1]
        where.append("(r.inputs LIKE ? ESCAPE '\\' OR r.outputs LIKE ? ESCAPE '\\' OR r.error LIKE ? ESCAPE '\\')")
        params += [like_pattern(as_json), like_pattern(as_json), like_pattern(q)]
    return store.query(
        "SELECT r.id, r.trace_id, r.kind, r.start_time, r.end_time, r.inputs, r.outputs, r.error, r.total_tokens, "
        "p.name AS caller, p.id AS caller_id "
        "FROM runs r LEFT JOIN runs p ON p.id = r.parent_id AND p.project_id = r.project_id "
        f"WHERE {' AND '.join(where)} ORDER BY r.start_time DESC LIMIT ? OFFSET ?",
        [*params, int(limit), int(offset)],
    )


def page_component(
    store: Store,
    name: str,
    component: str,
    *,
    caller: str = "",
    entry: bool = False,
    q: str = "",
    errors: bool = False,
    offset: int = 0,
    limit: int = 50,
) -> Optional[str]:
    project = store.query_one("SELECT * FROM projects WHERE name = ?", (name,))
    if project is None:
        return None
    if store.query_one("SELECT 1 FROM runs WHERE project_id = ? AND name = ? LIMIT 1", (project["id"], component)) is None:
        return None
    cm = build(store, project["id"])
    stats = cm.components.get(component)
    calls = component_calls(
        store, project["id"], component, caller=caller, entry=entry, q=q, errors=errors, limit=limit, offset=offset
    )

    def here(**changes: Any) -> str:
        query = {"caller": caller, "entry": "1" if entry else "", "q": q, "errors": "1" if errors else "", "offset": ""}
        query.update(changes)
        return _component_url(name, component, **query)

    rows = []
    for r in calls:
        when = f'<a href="{e(url("traces", r["trace_id"]))}#run-{e(r["id"])}">{e(fmt_time(r["start_time"]))}</a>'
        if r["caller_id"] is None:
            came_from = '<span class="muted">entry point</span>'
        else:
            came_from = f'<a href="{e(_component_url(name, r["caller"]))}">{e(r["caller"])}</a>'
        if r["error"]:
            status = '<span class="badge err">error</span>'
            result = _clip_html(r["error"], "err")
            if not _is_empty(r["outputs"]):
                result += _value_html(r["outputs"])
        else:
            status = '<span class="ok">ok</span>' if r["end_time"] else '<span class="muted">running</span>'
            result = _value_html(r["outputs"])
        rows.append(
            "<tr>"
            + f'<td class="nw">{when}</td>'
            + f'<td class="nw">{came_from}</td>'
            + f'<td class="num nw">{fmt_secs(render.latency(r))}</td>'
            + td(fmt_int(r["total_tokens"]) if r["total_tokens"] else "", True)
            + f'<td class="nw">{status}</td>'
            + f'<td class="io">{_value_html(r["inputs"])}</td>'
            + f'<td class="io">{result}</td>'
            + "</tr>"
        )
    headers = [("When", False), ("Called by", False), ("Time", True), ("Tokens", True), ("", False),
               ("What went in", False), ("What came out", False)]

    tiles, handoffs = "", ""
    if stats is not None:
        tiles = '<div class="tiles">' + "".join(
            [
                tile("calls", fmt_int(stats.calls)),
                tile("failed", fmt_int(stats.errors)),
                tile("median time", fmt_secs(stats.median) or "n/a"),
                tile("tokens per call", _per_call(stats) or "0"),
            ]
        ) + "</div>"
        called_by = "".join(
            f'<a href="{e(here(caller=who, entry=""))}">{e(who)} <span class="muted">{fmt_int(n)}</span></a>'
            if who is not None
            else f'<a href="{e(here(caller="", entry="1"))}">entry point <span class="muted">{fmt_int(n)}</span></a>'
            for who, n in stats.callers.most_common()
        )
        calls_to = "".join(
            f'<a href="{e(_component_url(name, who, caller=component))}">{e(who)} <span class="muted">{fmt_int(n)}</span></a>'
            for who, n in stats.callees.most_common()
        ) or '<span class="chip muted">nothing</span>'
        handoffs = (
            f'<div class="chips"><span class="muted">Called by:</span> {called_by}</div>'
            f'<div class="chips"><span class="muted">Calls:</span> {calls_to}</div>'
        )
        window = f'<p class="muted">Figures are from {_window_note(cm)}.</p>'
    else:
        window = f'<p class="muted">Not called in the latest {fmt_int(cm.traces)} traces; the calls below are older.</p>'

    showing = []
    if entry:
        showing.append("called as an entry point")
    elif caller:
        showing.append(f"called by <b>{e(caller)}</b>")
    if errors:
        showing.append("that failed")
    if q:
        showing.append(f"mentioning <b>{e(q)}</b>")
    filter_note = (
        f'<p>Showing calls {", ".join(showing)} · <a href="{e(_component_url(name, component))}">show all</a></p>'
        if showing
        else ""
    )
    form = (
        f'<form class="filters" method="get" action="{e(_component_url(name, component))}">'
        f'<input type="text" name="q" placeholder="text in the input, output or error" value="{e(q)}" size="34">'
        f'<input type="text" name="caller" placeholder="called by" value="{e(caller)}">'
        f'<label><input type="checkbox" name="errors" value="1"{" checked" if errors else ""}> failed only</label>'
        '<button type="submit">Filter</button></form>'
    )
    pager = ""
    if offset:
        pager += f'<a href="{e(here(offset=max(0, offset - limit) or ""))}">newer</a> '
    if len(calls) == limit:
        pager += f'<a href="{e(here(offset=offset + limit))}">older</a>'
    kind = stats.kind if stats is not None else (calls[0]["kind"] if calls else "")
    listing = render.table(headers, rows, empty="No calls match.").replace("<table>", '<table class="calls">', 1)
    body = (
        f"<style>{STYLE}</style><h1>{_kind_badge(kind or '')}{e(component)}</h1>"
        f'<p class="muted">component of project <a href="{e(url("projects", name))}">{e(name)}</a> · '
        f'<a href="{e(url("projects", name, "map"))}">call map</a></p>'
        f"{tiles}{window}{handoffs}"
        f'<h2>Calls <span class="muted">(newest first)</span></h2>{form}{filter_note}{listing}<p>{pager}</p>'
    )
    return render.layout(f"{component} in {name}", body)


# ------------------------------------------------------------------ as text
def text_tree(cm: CallMap) -> str:
    """The call tree for a terminal (``langtrail map``)."""
    rows = list(cm.tree())
    if not rows:
        return "nothing recorded yet"
    labels = ["  " * p.depth + p.name for p in rows]
    width = min(60, max(len(label) for label in labels))
    lines = []
    for p, label in zip(rows, labels, strict=True):
        failed = f"{p.errors} failed" if p.errors else ""
        lines.append(
            f"{label:<{width}}  {p.kind:<9}  {p.calls:>6} calls  {failed:<10}  "
            f"{fmt_secs(p.median) or '-':>9}  {(format(p.tokens, ',') + ' tok') if p.tokens else '':>14}".rstrip()
        )
    return "\n".join(lines)

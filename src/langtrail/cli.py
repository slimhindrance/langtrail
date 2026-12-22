# Copyright 2026 Chris Lindeman
# SPDX-License-Identifier: Apache-2.0

"""``langtrail`` command line: serve, export, projects, traces, map, show, prune."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

from langtrail import config
from langtrail._version import __author__, __version__
from langtrail.store import Store


def _store(args: argparse.Namespace) -> Store:
    path = Path(args.db).expanduser() if args.db else config.default_db_path()
    return Store(path)


def _fmt_secs(row: dict) -> str:
    from langtrail.viewer.render import fmt_secs, latency

    return fmt_secs(latency(row))


def cmd_serve(args: argparse.Namespace) -> int:
    from langtrail.viewer.server import serve  # imports http.server only here

    serve(str(_store(args).path), port=args.port)
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    from langtrail.viewer.render import page_trace

    page = page_trace(_store(args), args.trace_id, static=True)
    if page is None:
        print(f"trace {args.trace_id} not found", file=sys.stderr)
        return 1
    out = Path(args.output)
    out.write_text(page, encoding="utf-8")
    print(f"wrote {out}")
    return 0


def cmd_projects(args: argparse.Namespace) -> int:
    rows = _store(args).project_summaries()
    if args.json:
        print(json.dumps(rows, indent=2))
        return 0
    if not rows:
        print("no projects")
        return 0
    print(f"{'PROJECT':30} {'TRACES':>7} {'RUNS':>7} {'ERRORS':>7} {'IN TOK':>10} {'OUT TOK':>10}  LAST RUN")
    for r in rows:
        print(
            f"{r['name'][:30]:30} {r['trace_count']:>7} {r['run_count']:>7} {r['error_count']:>7} "
            f"{r['input_tokens']:>10} {r['output_tokens']:>10}  {(r['last_start'] or '')[:19]}"
        )
    return 0


def cmd_traces(args: argparse.Namespace) -> int:
    store = _store(args)
    project = store.query_one("SELECT id FROM projects WHERE name = ?", (args.project,))
    if project is None:
        print(f"project {args.project!r} not found", file=sys.stderr)
        return 1
    rows = store.list_traces(project["id"], name=args.name, tag=args.tag, errors_only=args.errors, limit=args.limit)
    if args.json:
        print(json.dumps(rows, indent=2))
        return 0
    for r in rows:
        status = "ERROR" if r["error_count"] else ("ok" if r["end_time"] else "running")
        print(f"{r['trace_id']}  {(r['start_time'] or '')[:19]}  {status:7} {_fmt_secs(r):>9}  {r['run_count']:>4} runs  {r['name']}")
    return 0


def cmd_map(args: argparse.Namespace) -> int:
    from langtrail.viewer import callmap

    store = _store(args)
    project = store.query_one("SELECT id FROM projects WHERE name = ?", (args.project,))
    if project is None:
        print(f"project {args.project!r} not found", file=sys.stderr)
        return 1
    cm = callmap.build(store, project["id"], args.traces)
    if args.json:
        rows = [
            {"component": p.name, "kind": p.kind, "depth": p.depth, "called_by": p.caller, "calls": p.calls,
             "failed": p.errors, "median_seconds": p.median, "tokens": p.tokens}
            for p in cm.tree()
        ]
        print(json.dumps(rows, indent=2))
        return 0
    print(callmap.text_tree(cm))
    if cm.traces < cm.total_traces:
        print(f"\n(from the latest {cm.traces} of {cm.total_traces} traces; --traces N to change)")
    return 0


def cmd_show(args: argparse.Namespace) -> int:
    runs = _store(args).trace_runs(args.trace_id)
    if not runs:
        print(f"trace {args.trace_id} not found", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(runs, indent=2))
        return 0
    base = min(r["order_key"].count(".") for r in runs)
    for r in runs:
        depth = r["order_key"].count(".") - base
        extra = json.loads(r["extra"] or "{}").get("metadata", {})
        model = f" [{extra.get('provider', '')} {extra.get('model', '')}]" if extra.get("model") else ""
        tokens = f" {r['total_tokens']} tok" if r.get("total_tokens") else ""
        err = "  ERROR: " + r["error"].splitlines()[0] if r.get("error") else ""
        print(f"{'  ' * depth}- {r['name']} ({r['kind']}){model} {_fmt_secs(r)}{tokens}{err}")
    return 0


def cmd_prune(args: argparse.Namespace) -> int:
    from langtrail.ledger import Ledger

    ledger = Ledger(db_path=_store(args).path)
    result = ledger.prune(args.older_than)
    ledger.cleanup()
    print(f"deleted {result['traces']} traces ({result['runs']} runs) older than {args.older_than} days")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="langtrail", description="Local trace records: view, export, prune.")
    parser.add_argument("--version", action="version", version=f"langtrail {__version__} by {__author__}")
    parser.add_argument("--db", help="database file (default: $LANGTRAIL_DB or ~/.langtrail/traces.db)")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("serve", help="run the record viewer on 127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("export", help="write one trace as a self-contained HTML file")
    p.add_argument("trace_id")
    p.add_argument("-o", "--output", required=True)
    p.set_defaults(func=cmd_export)

    p = sub.add_parser("projects", help="list projects")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_projects)

    p = sub.add_parser("traces", help="list a project's traces, newest first")
    p.add_argument("project")
    p.add_argument("--name")
    p.add_argument("--tag")
    p.add_argument("--errors", action="store_true", help="only traces containing an error")
    p.add_argument("--limit", type=int, default=50)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_traces)

    p = sub.add_parser("map", help="print which component calls which in a project, with counts, time and tokens")
    p.add_argument("project")
    p.add_argument("--traces", type=int, default=500, help="how many of the latest traces to use (default: 500)")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_map)

    p = sub.add_parser("show", help="print a trace as a tree")
    p.add_argument("trace_id")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_show)

    p = sub.add_parser("prune", help="delete traces older than N days")
    p.add_argument("--older-than", type=float, required=True, metavar="DAYS")
    p.set_defaults(func=cmd_prune)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())

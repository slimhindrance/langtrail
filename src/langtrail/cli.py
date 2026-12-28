# Copyright 2026 Chris Lindeman
# SPDX-License-Identifier: Apache-2.0

"""``langtrail`` command line: serve, export, projects, traces, map, show, prune, and (opt-in) collect, push and audit."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Optional, Sequence

from langtrail import config
from langtrail._version import __author__, __version__
from langtrail.store import Store


def _db_path(args: argparse.Namespace) -> Path:
    return Path(args.db).expanduser() if args.db else config.default_db_path()


def _store(args: argparse.Namespace) -> Store:
    return Store(_db_path(args))


def _fmt_secs(row: dict) -> str:
    from langtrail.viewer.render import fmt_secs, latency

    return fmt_secs(latency(row))


def cmd_serve(args: argparse.Namespace) -> int:
    from langtrail.viewer.server import serve  # imports http.server only here

    serve(str(_store(args).path), port=args.port)
    return 0


def _write_private(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` for the owner only.

    An exported trace holds everything the trace does, so it gets the same
    permissions as the database (``0600``), including when it replaces a file
    that was readable by others.
    """
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w", encoding="utf-8") as handle:
        handle.write(text)
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def cmd_export(args: argparse.Namespace) -> int:
    from langtrail.viewer.render import page_trace

    page = page_trace(_store(args), args.trace_id, static=True)
    if page is None:
        print(f"trace {args.trace_id} not found", file=sys.stderr)
        return 1
    out = Path(args.output)
    _write_private(out, page)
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

    ledger = Ledger(db_path=_store(args).path, endpoint="")  # a local file operation, whatever the environment says
    result = ledger.prune(args.older_than)
    ledger.cleanup()
    print(f"deleted {result['traces']} traces ({result['runs']} runs) older than {args.older_than} days")
    return 0


def cmd_collect(args: argparse.Namespace) -> int:
    import logging

    from langtrail.collector import collect  # imports http.server and ssl only here

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    try:
        collect(
            str(_db_path(args)),  # the settings are checked before the database is opened
            host=args.host,
            port=args.port,
            tls_cert=args.tls_cert,
            tls_key=args.tls_key,
            client_ca=args.client_ca,
            client_crl=args.client_crl,
            allow_cns=args.allow_cn,
            allow_anonymous=args.allow_anonymous,
            max_body=int(args.max_body_mb * 1024 * 1024),
            access_file=args.access,
        )
    except (ValueError, OSError) as exc:
        print(f"langtrail collect: {exc}", file=sys.stderr)
        return 2
    return 0


def cmd_push(args: argparse.Namespace) -> int:
    from langtrail import remote  # imports http.client and ssl only here

    endpoint = args.endpoint or config.endpoint()
    if not endpoint:
        print("langtrail push: no collector given; pass --endpoint or set LANGTRAIL_ENDPOINT", file=sys.stderr)
        return 2
    try:
        cfg = remote.RemoteConfig.resolve(
            endpoint, ca_file=args.ca_file, client_cert=args.client_cert, client_key=args.client_key
        )
        if not _db_path(args).exists():
            print(f"langtrail push: no database at {_db_path(args)}", file=sys.stderr)
            return 2
        store = _store(args)
        if args.check:
            info = remote.check(store, cfg)
            who = f", which sees this client as {info['client']!r}" if info.get("client") else ""
            print(f"reached the langtrail {info.get('version', '?')} collector at {cfg.address}{who}")
            granted = info.get("access")
            if isinstance(granted, dict):
                if granted.get("admin"):
                    print("its access policy makes this client an administrator")
                else:
                    print(f"its access policy lets this client write to: {', '.join(granted.get('write') or []) or 'nothing'}")
                    print(f"                               and read from: {', '.join(granted.get('read') or []) or 'nothing'}")
            print(f"{info['waiting']} records are waiting to be sent")
            return 0
        result = remote.push(store, cfg, everything=args.all)
    except (ValueError, OSError) as exc:
        print(f"langtrail push: {exc}", file=sys.stderr)
        return 2
    if args.all:
        print(f"queued {result['queued']} records from {store.path}")
    print(f"sent {result['sent']} records to {cfg.address}; {result['remaining']} still waiting")
    if result["remaining"]:
        reason = (
            "another process is sending this database right now"
            if result["status"] == "standby"
            else "the collector could not be reached or did not accept them; see the warning above"
        )
        print(f"not everything was sent: {reason}", file=sys.stderr)
        return 1
    return 0


def cmd_audit(args: argparse.Namespace) -> int:
    import json

    from langtrail import audit

    if not _db_path(args).exists():
        print(f"langtrail audit: no database at {_db_path(args)}", file=sys.stderr)
        return 2
    store = _store(args)
    if not audit.exists(store):
        print(f"langtrail audit: {store.path} has no audit log (it is kept by a collector started with --access)", file=sys.stderr)
        return 2
    if args.audit_command == "verify":
        expect = None
        if args.expect:
            seq, _, digest = args.expect.partition(":")
            if not seq.isdigit() or len(digest) != 64:
                print("langtrail audit: --expect takes SEQ:HASH as printed by an earlier verify", file=sys.stderr)
                return 2
            expect = (int(seq), digest.lower())
        result = audit.verify(store, expect)
        if result.ok:
            if result.head is None:
                print("the audit log is empty")
            else:
                print(f"{result.entries} entries, chain intact")
                print(f"head: {result.head[0]}:{result.head[1]}")
            return 0
        print(f"AUDIT LOG NOT INTACT: {result.problem}", file=sys.stderr)
        good = f"entry {result.head[0]}" if result.head else "nothing"
        print(f"{result.entries} entries checked before that; the last good one is {good}", file=sys.stderr)
        return 1
    rows = audit.entries(store, limit=args.limit, actor=args.actor, action=args.action, outcome=args.outcome)
    for row in reversed(rows):  # oldest of the selection first, like a log file
        if args.json:
            print(json.dumps(row, separators=(",", ":")))
        else:
            detail = json.dumps(row["detail"], separators=(",", ":"), sort_keys=True) if row["detail"] else ""
            print(
                f"{row['seq']:>7}  {row['at'][:19]}  {row['actor'] or '-':<24}  {row['address'] or '-':<15}  "
                f"{row['action']:<19}  {row['outcome']:<9}  {row['target'] or ''}  {detail}".rstrip()
            )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="langtrail", description="Local trace records: view, export, prune; optionally share them through a collector.")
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

    p = sub.add_parser(
        "collect",
        help="run a shared collector: the viewer plus an endpoint other hosts send records to",
        description="Run a collector. On anything but a loopback address it requires TLS and client certificates.",
    )
    p.add_argument("--host", default="127.0.0.1", help="address to listen on (default: 127.0.0.1)")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--tls-cert", metavar="FILE", help="the collector's certificate (PEM)")
    p.add_argument("--tls-key", metavar="FILE", help="its private key, if not in the same file; must have no passphrase")
    p.add_argument("--client-ca", metavar="FILE", help="require a client certificate issued by this CA (PEM)")
    p.add_argument("--client-crl", metavar="FILE", help="refuse client certificates this revocation list revokes (PEM)")
    p.add_argument("--allow-cn", action="append", metavar="NAME", help="only admit certificates with this common name (repeatable)")
    p.add_argument("--allow-anonymous", action="store_true", help="accept clients without a certificate on a non-loopback address")
    p.add_argument("--max-body-mb", type=float, default=32.0, metavar="MB", help="largest request accepted (default: 32)")
    p.add_argument(
        "--access", metavar="FILE",
        help="a policy file saying which certificate may read and write which projects; also turns on the audit log",
    )
    p.set_defaults(func=cmd_collect)

    p = sub.add_parser(
        "audit",
        help="check or print a collector's audit log",
        description="Work with the audit log a collector keeps when started with --access.",
    )
    audit_sub = p.add_subparsers(dest="audit_command", required=True)
    v = audit_sub.add_parser("verify", help="check that no entry was changed, removed or reordered")
    v.add_argument("--expect", metavar="SEQ:HASH", help="also require that this earlier head of the chain is still in it")
    v.set_defaults(func=cmd_audit)
    v = audit_sub.add_parser("show", help="print entries, most recent last")
    v.add_argument("--limit", type=int, default=50)
    v.add_argument("--actor", metavar="NAME", help="only this certificate name")
    v.add_argument("--action", metavar="ACTION", help="only this action, e.g. read.trace or write.batch")
    v.add_argument("--outcome", metavar="OUTCOME", help="only this outcome, e.g. denied")
    v.add_argument("--json", action="store_true", help="one JSON object per line")
    v.set_defaults(func=cmd_audit)

    p = sub.add_parser(
        "push",
        help="send records waiting in this database to a collector",
        description="Send what a ledger could not deliver. With --all, send every record in the database.",
    )
    p.add_argument("--endpoint", metavar="URL", help="the collector (default: $LANGTRAIL_ENDPOINT)")
    p.add_argument("--ca-file", metavar="FILE", help="CA used to verify the collector (default: $LANGTRAIL_CA_FILE, then the system's)")
    p.add_argument("--client-cert", metavar="FILE", help="this client's certificate (default: $LANGTRAIL_CLIENT_CERT)")
    p.add_argument("--client-key", metavar="FILE", help="its private key (default: $LANGTRAIL_CLIENT_KEY)")
    p.add_argument("--all", action="store_true", help="queue every run and feedback record in the database first")
    p.add_argument("--check", action="store_true", help="only test the connection and report what is waiting")
    p.set_defaults(func=cmd_push)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())

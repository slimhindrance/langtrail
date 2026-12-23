# Copyright 2026 Chris Lindeman
# SPDX-License-Identifier: Apache-2.0

"""``Ledger``: the local store handle.

Run and feedback writes are serialized in the caller's thread, then queued and
written to SQLite by one background thread in batches (one transaction per
batch). ``flush()`` blocks until the queue is empty, and every ledger registers
an ``atexit`` flush. Dataset, example and project writes are synchronous.
Nothing here opens a network connection.
"""

from __future__ import annotations

import atexit
import datetime as dt
import json
import logging
import os
import platform
import queue
import random
import threading
import uuid
import weakref
from pathlib import Path
from typing import Any, Callable, Iterator, Optional, Sequence, Union

from langtrail import config, serde
from langtrail._version import __version__
from langtrail.schemas import (
    Attachment,
    Dataset,
    Example,
    Feedback,
    Project,
    Run,
    ensure_uuid,
    parse_time,
)
from langtrail.store import Store, iso, now_iso

logger = logging.getLogger(__name__)

HideSpec = Union[bool, Callable[[dict], dict], None]

_STOP = object()


# ---------------------------------------------------------------- runtime info
def _git_commit(start: Path) -> Optional[dict]:
    """Read the current commit from ``.git`` files directly (no subprocess)."""
    try:
        here = start.resolve()
        for directory in (here, *here.parents):
            git = directory / ".git"
            if git.is_file():  # worktree / submodule: "gitdir: <path>"
                text = git.read_text().strip()
                if not text.startswith("gitdir:"):
                    return None
                git = (directory / text.split(":", 1)[1].strip()).resolve()
            if not git.is_dir():
                continue
            head = (git / "HEAD").read_text().strip()
            if not head.startswith("ref:"):
                return {"commit": head}
            ref = head.split(":", 1)[1].strip()
            info = {"branch": ref.rsplit("/", 1)[-1] if ref.startswith("refs/heads/") else ref}
            common = git
            commondir = git / "commondir"
            if commondir.is_file():
                common = (git / commondir.read_text().strip()).resolve()
            for base in (git, common):
                ref_file = base / ref
                if ref_file.is_file():
                    info["commit"] = ref_file.read_text().strip()
                    return info
            packed = common / "packed-refs"
            if packed.is_file():
                for line in packed.read_text().splitlines():
                    if line.endswith(" " + ref):
                        info["commit"] = line.split(" ", 1)[0]
                        return info
            return info
    except (OSError, ValueError):
        return None
    return None


_RUNTIME: Optional[dict] = None


def runtime_info() -> dict:
    """Small runtime block stored in ``extra.runtime`` (computed once)."""
    global _RUNTIME
    if _RUNTIME is None:
        info = {
            "sdk": "langtrail",
            "sdk_version": __version__,
            "runtime": "python",
            "runtime_version": platform.python_version(),
            "py_implementation": platform.python_implementation(),
            "platform": platform.platform(),
        }
        git = _git_commit(Path.cwd())
        if git and git.get("commit"):
            info["git_commit"] = git["commit"]
            if git.get("branch"):
                info["git_branch"] = git["branch"]
        _RUNTIME = info
    return dict(_RUNTIME)


# ------------------------------------------------------------- default ledger
_DEFAULT_LEDGERS: dict[str, "Ledger"] = {}
_DEFAULT_LOCK = threading.Lock()


def default_ledger() -> "Ledger":
    """The shared ledger for the current ``LANGTRAIL_DB`` path."""
    path = str(config.default_db_path())
    with _DEFAULT_LOCK:
        ledger = _DEFAULT_LEDGERS.get(path)
        if ledger is None:
            ledger = Ledger(db_path=path)
            _DEFAULT_LEDGERS[path] = ledger
        return ledger


def _flush_at_exit(ref: "weakref.ReferenceType[Ledger]") -> None:
    ledger = ref()
    if ledger is not None:
        try:
            ledger.flush()
        except Exception:  # pragma: no cover - best effort at shutdown
            logger.exception("langtrail: flush at exit failed")
        if ledger._forwarder is not None:
            try:
                waiting = ledger.flush_remote()
            except Exception:  # pragma: no cover - best effort at shutdown
                logger.exception("langtrail: sending to the collector at exit failed")
            else:
                if waiting:
                    logger.warning(
                        "langtrail: %d records have not reached the collector yet. They are safe in %s and are "
                        "sent the next time this database is used with an endpoint, or by `langtrail push`.",
                        waiting,
                        ledger.db_path,
                    )


def _to_json_or_none(value: Any) -> Optional[str]:
    return None if value is None else serde.dumps(value)


def _uuid_str(value: Any) -> Optional[str]:
    return None if value is None else str(ensure_uuid(value))


def _int_or_none(value: Any) -> Optional[int]:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _usage_columns(extra: Optional[dict]) -> dict:
    metadata = (extra or {}).get("metadata") or {}
    cols: dict[str, Any] = {}
    if metadata.get("provider"):
        cols["provider"] = str(metadata["provider"])
    model = metadata.get("model_base") or metadata.get("model")
    if model:
        cols["model"] = str(model)
    usage = metadata.get("usage")
    if not isinstance(usage, dict):
        return cols
    details = usage.get("input_token_details") or {}
    return {
        **cols,
        "input_tokens": _int_or_none(usage.get("input_tokens")),
        "output_tokens": _int_or_none(usage.get("output_tokens")),
        "total_tokens": _int_or_none(usage.get("total_tokens")),
        "cache_read_tokens": _int_or_none(details.get("cache_read")),
        "cache_creation_tokens": _int_or_none(details.get("cache_creation")),
    }


def _loads(text: Optional[str], default: Any = None) -> Any:
    if text is None:
        return default
    try:
        return json.loads(text)
    except ValueError:
        return default


def _score_out(value: Any) -> Any:
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def row_to_run(row: dict) -> Run:
    return Run(
        id=uuid.UUID(row["id"]),
        name=row.get("name") or "Unnamed",
        kind=row.get("kind") or "chain",
        start_time=parse_time(row.get("start_time")),  # type: ignore[arg-type]
        end_time=parse_time(row.get("end_time")),
        trace_id=uuid.UUID(row["trace_id"]) if row.get("trace_id") else uuid.UUID(row["id"]),
        order_key=row.get("order_key") or "",
        inputs=_loads(row.get("inputs"), {}) or {},
        outputs=_loads(row.get("outputs")),
        error=row.get("error"),
        events=_loads(row.get("events"), []) or [],
        tags=_loads(row.get("tags"), []) or [],
        extra=_loads(row.get("extra"), {}) or {},
        spec=_loads(row.get("spec")),
        example_id=ensure_uuid(row.get("example_id"), accept_null=True),
        parent_id=ensure_uuid(row.get("parent_id"), accept_null=True),
        project_id=ensure_uuid(row.get("project_id"), accept_null=True),
        project=row.get("project"),
    )


def row_to_feedback(row: dict) -> Feedback:
    return Feedback(
        id=uuid.UUID(row["id"]),
        key=row["key"],
        run_id=ensure_uuid(row.get("run_id"), accept_null=True),
        trace_id=ensure_uuid(row.get("trace_id"), accept_null=True),
        project_id=ensure_uuid(row.get("project_id"), accept_null=True),
        score=_score_out(row.get("score")),
        value=_loads(row.get("value")),
        comment=row.get("comment"),
        correction=_loads(row.get("correction")),
        source_type=row.get("source_type") or "api",
        source_info=_loads(row.get("source_info"), {}) or {},
        source_run_id=ensure_uuid(row.get("source_run_id"), accept_null=True),
        feedback_config=_loads(row.get("feedback_config")),
        comparative_assessment_id=ensure_uuid(row.get("comparative_assessment_id"), accept_null=True),
        feedback_group_id=ensure_uuid(row.get("feedback_group_id"), accept_null=True),
        extra=_loads(row.get("extra")),
        error=bool(row.get("error")),
        created_at=parse_time(row.get("created_at")),
        modified_at=parse_time(row.get("modified_at")),
    )


def row_to_project(row: dict) -> Project:
    return Project(
        id=uuid.UUID(row["id"]),
        name=row["name"],
        description=row.get("description"),
        dataset_id=ensure_uuid(row.get("dataset_id"), accept_null=True),
        metadata=_loads(row.get("metadata"), {}) or {},
        start_time=parse_time(row.get("start_time")),
        end_time=parse_time(row.get("end_time")),
    )


def row_to_dataset(row: dict) -> Dataset:
    return Dataset(
        id=uuid.UUID(row["id"]),
        name=row["name"],
        description=row.get("description"),
        data_type=row.get("data_type"),
        metadata=_loads(row.get("metadata"), {}) or {},
        created_at=parse_time(row.get("created_at")),
        modified_at=parse_time(row.get("modified_at")),
        example_count=row.get("example_count"),
    )


def row_to_example(row: dict) -> Example:
    return Example(
        id=uuid.UUID(row["id"]),
        dataset_id=uuid.UUID(row["dataset_id"]),
        inputs=_loads(row.get("inputs"), {}) or {},
        outputs=_loads(row.get("outputs")),
        metadata=_loads(row.get("metadata"), {}) or {},
        created_at=parse_time(row.get("created_at")),
        modified_at=parse_time(row.get("modified_at")),
        source_run_id=ensure_uuid(row.get("source_run_id"), accept_null=True),
    )


class Ledger:
    """Handle on the local store. ``Ledger(db_path=...)`` or ``LANGTRAIL_DB`` picks the file.

    With ``endpoint`` (or ``LANGTRAIL_ENDPOINT``) every record is also sent to
    a collector; see ``langtrail.remote``. Pass ``endpoint=""`` to keep a
    ledger local even when the environment variable is set.
    """

    def __init__(
        self,
        db_path: Optional[Union[str, os.PathLike]] = None,
        *,
        hide_inputs: HideSpec = None,
        hide_outputs: HideSpec = None,
        hide_metadata: HideSpec = None,
        sampling_rate: Optional[float] = None,
        batch_size: int = 100,
        endpoint: Optional[str] = None,
        ca_file: Optional[str] = None,
        client_cert: Optional[str] = None,
        client_key: Optional[str] = None,
    ) -> None:
        self.db_path = Path(db_path).expanduser() if db_path else config.default_db_path()
        self.store = Store(self.db_path)
        self._forwarder: Any = None
        self._outbox: Any = None
        if endpoint is None:
            endpoint = config.endpoint()
        if endpoint:
            # The modules that open connections are loaded here and nowhere else,
            # so a ledger without an endpoint never imports them.
            from langtrail import remote, wire

            cfg = remote.RemoteConfig.resolve(
                endpoint, ca_file=ca_file, client_cert=client_cert, client_key=client_key
            )
            self._forwarder = remote.Forwarder(self.store, cfg)
            self._outbox = wire.encode_op
        self._hide_inputs = config.hide_inputs_env() if hide_inputs is None else hide_inputs
        self._hide_outputs = config.hide_outputs_env() if hide_outputs is None else hide_outputs
        self._hide_metadata = config.hide_metadata_env() if hide_metadata is None else hide_metadata
        rate = sampling_rate if sampling_rate is not None else config.sampling_rate()
        if rate is not None and not 0 <= rate <= 1:
            raise ValueError(f"sampling_rate must be in [0, 1], got {rate}")
        self.sampling_rate = rate
        self._dropped_traces: set[str] = set()
        self._sampling_lock = threading.Lock()
        self._batch_size = max(1, int(batch_size))
        self._queue: "queue.Queue[Any]" = queue.Queue()
        self._thread: Optional[threading.Thread] = None
        self._thread_lock = threading.Lock()
        self._closed = False
        atexit.register(_flush_at_exit, weakref.ref(self))

    def __repr__(self) -> str:
        return f"Ledger(db_path={str(self.db_path)!r})"

    # ------------------------------------------------------------ the writer
    def _ensure_writer(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        with self._thread_lock:
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(
                    target=self._writer_loop, name="langtrail-writer", daemon=True
                )
                self._thread.start()

    def _enqueue(self, kind: str, payload: Any) -> None:
        if self._closed:
            # After cleanup() writes go straight to the database.
            self.store.write_batch([(kind, payload)], outbox=self._outbox)
            if self._forwarder is not None:
                self._forwarder.notify()
            return
        self._queue.put((kind, payload))
        self._ensure_writer()

    def _writer_loop(self) -> None:
        q = self._queue
        while True:
            item = q.get()
            if item is _STOP:
                q.task_done()
                return
            batch = [item]
            stop_seen = False
            while len(batch) < self._batch_size:
                try:
                    nxt = q.get_nowait()
                except queue.Empty:
                    break
                if nxt is _STOP:
                    stop_seen = True
                    break
                batch.append(nxt)
            self._write(batch)
            for _ in batch:
                q.task_done()
            if stop_seen:
                q.task_done()
                return

    def _write(self, batch: list) -> None:
        try:
            self._write_all(batch)
        finally:
            if self._forwarder is not None:
                self._forwarder.notify()

    def _write_all(self, batch: list) -> None:
        try:
            self.store.write_batch(batch, outbox=self._outbox)
            return
        except Exception:
            logger.exception("langtrail: batch write failed; retrying items one by one")
        for op in batch:
            try:
                self.store.write_batch([op], outbox=self._outbox)
            except Exception:
                logger.exception("langtrail: dropping a record that could not be written")

    def flush(self) -> None:
        """Block until every queued write is in the database."""
        thread = self._thread
        if thread is None:
            return
        if threading.current_thread() is thread:
            return
        if not thread.is_alive():
            # The writer died (e.g. interpreter teardown); drain inline.
            pending = []
            while True:
                try:
                    item = self._queue.get_nowait()
                except queue.Empty:
                    break
                if item is not _STOP:
                    pending.append(item)
                self._queue.task_done()
            if pending:
                self._write(pending)
            return
        self._queue.join()

    def flush_remote(self, timeout: Optional[float] = None) -> int:
        """Send what is waiting for the collector; returns how many records are still waiting.

        Waits up to ``timeout`` seconds (default ``LANGTRAIL_FLUSH_TIMEOUT``) and
        gives up sooner if the collector cannot be reached. Records that stay
        behind are not lost: they are sent later. Returns 0 without an endpoint.
        """
        self.flush()
        if self._forwarder is None:
            return 0
        return self._forwarder.drain(self._forwarder.cfg.flush_timeout if timeout is None else timeout)

    def cleanup(self) -> None:
        """Flush and stop the writer thread. Later writes are synchronous."""
        self.flush()
        self._closed = True
        thread = self._thread
        if thread is not None and thread.is_alive():
            self._queue.put(_STOP)
            thread.join(timeout=10)
        if self._forwarder is not None:
            self.flush_remote()
            self._forwarder.close()

    close = cleanup

    def _read_store(self) -> Store:
        self.flush()
        return self.store

    # ---------------------------------------------------------------- hiding
    @staticmethod
    def _apply_hide(spec: HideSpec, data: Any, what: str) -> Any:
        if data is None or spec is None or spec is False:
            return data
        if spec is True:
            return {}
        try:
            plain = serde.loads(serde.dumps(data))
            return spec(plain)
        except Exception:
            logger.warning("langtrail: hide_%s raised; storing an empty dict instead", what)
            return {}

    # ------------------------------------------------------------- run rows
    def _should_keep(self, run_id: str, trace_id: str, is_create: bool) -> bool:
        if self.sampling_rate is None:
            return True
        with self._sampling_lock:
            if trace_id in self._dropped_traces:
                if not is_create and run_id == trace_id:
                    self._dropped_traces.discard(trace_id)
                return False
            if is_create and run_id == trace_id:
                if random.random() >= self.sampling_rate:
                    self._dropped_traces.add(trace_id)
                    return False
            return True

    def _prepare_attachments(self, attachments: Optional[dict], allow_fs: bool) -> list:
        prepared = []
        for name, value in (attachments or {}).items():
            if "." in name:
                logger.warning("langtrail: skipping attachment %r: names may not contain '.'", name)
                continue
            try:
                mime_type, data = value
            except (TypeError, ValueError):
                logger.warning("langtrail: skipping attachment %r: expected (mime_type, data)", name)
                continue
            if isinstance(data, Path):
                if not allow_fs:
                    logger.warning(
                        "langtrail: skipping file attachment %r; pass allow_file_attachments=True to read files",
                        name,
                    )
                    continue
                try:
                    data = data.read_bytes()
                except OSError as exc:
                    logger.warning("langtrail: could not read attachment %r: %s", name, exc)
                    continue
            if isinstance(data, (bytes, bytearray, memoryview)):
                prepared.append((name, str(mime_type), bytes(data)))
            else:
                logger.warning("langtrail: skipping attachment %r: data must be bytes or a Path", name)
        return prepared

    def _row(self, run: dict, *, is_create: bool) -> dict:
        row: dict[str, Any] = {"id": str(ensure_uuid(run.get("id")))}
        row["name"] = run.get("name")
        row["kind"] = run.get("kind")
        start = run.get("start_time")
        if start is None and is_create:
            start = dt.datetime.now(dt.timezone.utc)
        row["start_time"] = iso(parse_time(start)) if start is not None else None
        end = run.get("end_time")
        row["end_time"] = iso(parse_time(end)) if end is not None else None
        inputs = self._apply_hide(self._hide_inputs, run.get("inputs"), "inputs")
        outputs = self._apply_hide(self._hide_outputs, run.get("outputs"), "outputs")
        row["inputs"] = _to_json_or_none(inputs)
        row["outputs"] = _to_json_or_none(outputs)
        error = run.get("error")
        row["error"] = None if error is None else str(error)
        row["events"] = _to_json_or_none(run.get("events"))
        row["tags"] = _to_json_or_none(run.get("tags"))
        extra = run.get("extra")
        if extra is not None or is_create:
            extra = dict(extra or {})
            metadata = dict(extra.get("metadata") or {})
            if run.get("revision_id"):
                metadata["revision_id"] = run["revision_id"]
            usage_cols = _usage_columns({"metadata": metadata})
            hidden = self._apply_hide(self._hide_metadata, metadata, "metadata")
            extra["metadata"] = hidden if hidden is not None else {}
            extra["runtime"] = {**runtime_info(), **(extra.get("runtime") or {})}
            row["extra"] = serde.dumps(extra)
            row.update(usage_cols)
        spec = run.get("spec")
        if isinstance(spec, dict) and "graph" in spec:
            spec = {k: v for k, v in spec.items() if k != "graph"}
        row["spec"] = _to_json_or_none(spec)
        row["example_id"] = _uuid_str(run.get("example_id"))
        row["parent_id"] = _uuid_str(run.get("parent_id"))
        trace_id = run.get("trace_id")
        row["trace_id"] = _uuid_str(trace_id) if trace_id is not None else (row["id"] if is_create else None)
        key = run.get("order_key")
        if not key and is_create:
            from langtrail.run_node import order_key_segment

            key = order_key_segment(parse_time(row["start_time"]), row["id"])  # type: ignore[arg-type]
        row["order_key"] = key
        return row

    def create_run(
        self,
        name: str,
        inputs: dict,
        kind: str,
        *,
        project: Optional[str] = None,
        revision_id: Optional[str] = None,
        allow_file_attachments: bool = False,
        attachments: Optional[dict] = None,
        **kwargs: Any,
    ) -> None:
        """Queue a create record (an upsert keyed by run id)."""
        run = dict(kwargs, name=name, inputs=inputs, kind=kind, revision_id=revision_id)
        project = project or kwargs.get("project") or config.default_project()
        row = self._row(run, is_create=True)
        if not self._should_keep(row["id"], row["trace_id"], True):
            return
        payload = {
            "row": row,
            "project": project,
            "attachments": self._prepare_attachments(attachments, allow_file_attachments),
        }
        self._enqueue("run_create", payload)

    def update_run(
        self,
        run_id: Any,
        *,
        attachments: Optional[dict] = None,
        allow_file_attachments: bool = False,
        **kwargs: Any,
    ) -> None:
        """Queue an update record. Updates for runs that were never created are dropped."""
        run = dict(kwargs, id=run_id)
        if run.get("end_time") is None:
            run["end_time"] = dt.datetime.now(dt.timezone.utc)
        row = self._row(run, is_create=False)
        trace_id = row["trace_id"] or row["id"]
        if not self._should_keep(row["id"], trace_id, False):
            return
        payload = {
            "row": row,
            "attachments": self._prepare_attachments(attachments, allow_file_attachments),
        }
        self._enqueue("run_update", payload)

    # ------------------------------------------------------------- run reads
    def read_run(self, run_id: Any, load_children: bool = False) -> Run:
        store = self._read_store()
        row = store.run_row(str(ensure_uuid(run_id)))
        if row is None:
            raise LookupError(f"Run {run_id} not found")
        run = row_to_run(row)
        if load_children:
            runs = [row_to_run(r) for r in store.trace_runs(str(run.trace_id))]
            by_id = {r.id: r for r in runs}
            by_id[run.id] = run
            for r in runs:
                if r.id != run.id and r.parent_id in by_id and r.order_key.startswith(run.order_key):
                    by_id[r.parent_id].children.append(by_id[r.id])
        return run

    def get_trace(self, trace_id: Any) -> list[Run]:
        """All runs of a trace in execution (``order_key``) order."""
        store = self._read_store()
        return [row_to_run(r) for r in store.trace_runs(str(ensure_uuid(trace_id)))]

    def list_runs(
        self,
        *,
        project: Optional[str] = None,
        project_id: Any = None,
        trace_id: Any = None,
        kind: Optional[str] = None,
        name: Optional[str] = None,
        error: Optional[bool] = None,
        is_root: Optional[bool] = None,
        example_id: Any = None,
        run_ids: Optional[Sequence[Any]] = None,
        tag: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> Iterator[Run]:
        store = self._read_store()
        where: list[str] = []
        params: list[Any] = []
        if project is not None:
            where.append("p.name = ?")
            params.append(project)
        if project_id is not None:
            where.append("r.project_id = ?")
            params.append(str(ensure_uuid(project_id)))
        if trace_id is not None:
            where.append("r.trace_id = ?")
            params.append(str(ensure_uuid(trace_id)))
        if kind is not None:
            where.append("r.kind = ?")
            params.append(kind)
        if name is not None:
            where.append("r.name = ?")
            params.append(name)
        if error is not None:
            where.append("r.error IS NOT NULL" if error else "r.error IS NULL")
        if is_root is not None:
            where.append("r.parent_id IS NULL" if is_root else "r.parent_id IS NOT NULL")
        if example_id is not None:
            where.append("r.example_id = ?")
            params.append(str(ensure_uuid(example_id)))
        if run_ids is not None:
            ids = [str(ensure_uuid(r)) for r in run_ids] or [""]
            where.append(f"r.id IN ({','.join('?' for _ in ids)})")
            params.extend(ids)
        if tag is not None:
            where.append("EXISTS (SELECT 1 FROM json_each(r.tags) WHERE json_each.value = ?)")
            params.append(tag)
        sql = "SELECT r.*, p.name AS project FROM runs r LEFT JOIN projects p ON p.id = r.project_id"
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY r.start_time DESC, r.order_key"
        if limit is not None:
            sql += f" LIMIT {int(limit)}"
        for row in store.query(sql, params):
            yield row_to_run(row)

    def read_attachment(self, run_id: Any, name: str) -> Attachment:
        row = self._read_store().query_one(
            "SELECT mime_type, data FROM attachments WHERE run_id = ? AND name = ?",
            (str(ensure_uuid(run_id)), name),
        )
        if row is None:
            raise LookupError(f"Attachment {name!r} not found on run {run_id}")
        return Attachment(row["mime_type"], bytes(row["data"]))

    # -------------------------------------------------------------- projects
    def create_project(
        self,
        name: str,
        *,
        description: Optional[str] = None,
        dataset_id: Any = None,
        metadata: Optional[dict] = None,
        project_id: Any = None,
    ) -> Project:
        self.flush()
        pid = str(ensure_uuid(project_id))
        start = now_iso()
        with self.store.transaction() as conn:
            exists = conn.execute("SELECT 1 FROM projects WHERE name = ?", (name,)).fetchone()
            if exists:
                raise ValueError(f"Project {name!r} already exists")
            conn.execute(
                "INSERT INTO projects (id, name, description, dataset_id, metadata, start_time) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    pid,
                    name,
                    description,
                    _uuid_str(dataset_id),
                    serde.dumps(metadata or {}),
                    start,
                ),
            )
        return self.read_project(project_id=pid)

    def read_project(self, name: Optional[str] = None, *, project_id: Any = None) -> Project:
        store = self._read_store()
        if project_id is not None:
            row = store.query_one("SELECT * FROM projects WHERE id = ?", (str(ensure_uuid(project_id)),))
        elif name is not None:
            row = store.query_one("SELECT * FROM projects WHERE name = ?", (name,))
        else:
            raise ValueError("Pass name or project_id")
        if row is None:
            raise LookupError(f"Project {name or project_id} not found")
        return row_to_project(row)

    def has_project(self, name: str) -> bool:
        return self._read_store().query_one("SELECT 1 FROM projects WHERE name = ?", (name,)) is not None

    def list_projects(self, *, dataset_id: Any = None) -> list[Project]:
        store = self._read_store()
        if dataset_id is not None:
            rows = store.query(
                "SELECT * FROM projects WHERE dataset_id = ? ORDER BY start_time DESC",
                (str(ensure_uuid(dataset_id)),),
            )
        else:
            rows = store.query("SELECT * FROM projects ORDER BY start_time DESC")
        return [row_to_project(r) for r in rows]

    def update_project(
        self,
        project_id: Any,
        *,
        description: Optional[str] = None,
        metadata: Optional[dict] = None,
        end_time: Optional[dt.datetime] = None,
    ) -> Project:
        """Update a project; ``metadata`` is merged into the existing metadata."""
        project = self.read_project(project_id=project_id)
        merged = dict(project.metadata)
        merged.update(metadata or {})
        self.store.execute(
            "UPDATE projects SET description = COALESCE(?, description), metadata = ?, "
            "end_time = COALESCE(?, end_time) WHERE id = ?",
            (description, serde.dumps(merged), iso(end_time), str(project.id)),
        )
        return self.read_project(project_id=project.id)

    def delete_project(self, *, name: Optional[str] = None, project_id: Any = None) -> None:
        project = self.read_project(name, project_id=project_id)
        pid = str(project.id)
        with self.store.transaction() as conn:
            conn.execute(
                "DELETE FROM feedback WHERE project_id = ? OR run_id IN (SELECT id FROM runs WHERE project_id = ?)",
                (pid, pid),
            )
            conn.execute("DELETE FROM attachments WHERE run_id IN (SELECT id FROM runs WHERE project_id = ?)", (pid,))
            conn.execute("DELETE FROM runs WHERE project_id = ?", (pid,))
            conn.execute("DELETE FROM projects WHERE id = ?", (pid,))

    # -------------------------------------------------------------- feedback
    def create_feedback(
        self,
        run_id: Any = None,
        key: str = "unnamed",
        *,
        score: Union[bool, int, float, None] = None,
        value: Any = None,
        trace_id: Any = None,
        correction: Any = None,
        comment: Optional[str] = None,
        source_info: Optional[dict] = None,
        source_type: str = "api",
        source_run_id: Any = None,
        feedback_id: Any = None,
        feedback_config: Optional[dict] = None,
        project_id: Any = None,
        comparative_assessment_id: Any = None,
        feedback_group_id: Any = None,
        extra: Optional[dict] = None,
        error: Optional[bool] = None,
        **_ignored: Any,
    ) -> Feedback:
        """Record feedback on a run (or, with ``project_id``, on a whole assessment)."""
        if project_id is not None and (run_id is not None or trace_id is not None):
            raise ValueError("project_id cannot be combined with run_id or trace_id")
        if score is not None and not isinstance(score, (bool, int, float)):
            raise TypeError(f"score must be a bool, int or float, got {type(score).__name__}")
        if isinstance(score, float):
            score = round(score, 4)
        source_type = getattr(source_type, "value", source_type)
        fid = ensure_uuid(feedback_id)
        now = dt.datetime.now(dt.timezone.utc)
        if error is None:
            error = bool((extra or {}).get("error"))
        row = {
            "id": str(fid),
            "run_id": _uuid_str(run_id),
            "trace_id": _uuid_str(trace_id),
            "project_id": _uuid_str(project_id),
            "key": key,
            "score": None if score is None else float(score),
            "value": _to_json_or_none(value),
            "comment": comment,
            "correction": _to_json_or_none(correction),
            "source_type": str(source_type),
            "source_info": serde.dumps(source_info or {}),
            "source_run_id": _uuid_str(source_run_id),
            "feedback_config": _to_json_or_none(feedback_config),
            "comparative_assessment_id": _uuid_str(comparative_assessment_id),
            "feedback_group_id": _uuid_str(feedback_group_id),
            "extra": _to_json_or_none(extra),
            "error": 1 if error else 0,
            "created_at": iso(now),
            "modified_at": iso(now),
        }
        self._enqueue("feedback", row)
        return row_to_feedback(row)

    def read_feedback(self, feedback_id: Any) -> Feedback:
        row = self._read_store().query_one("SELECT * FROM feedback WHERE id = ?", (str(ensure_uuid(feedback_id)),))
        if row is None:
            raise LookupError(f"Feedback {feedback_id} not found")
        return row_to_feedback(row)

    def list_feedback(
        self,
        *,
        run_ids: Optional[Sequence[Any]] = None,
        feedback_key: Optional[Union[str, Sequence[str]]] = None,
        project_id: Any = None,
        source_type: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> Iterator[Feedback]:
        store = self._read_store()
        where: list[str] = []
        params: list[Any] = []
        if run_ids is not None:
            ids = [str(ensure_uuid(r)) for r in run_ids] or [""]
            where.append(f"run_id IN ({','.join('?' for _ in ids)})")
            params += ids
        if feedback_key is not None:
            keys = [feedback_key] if isinstance(feedback_key, str) else list(feedback_key)
            where.append(f"key IN ({','.join('?' for _ in keys)})")
            params += keys
        if project_id is not None:
            where.append("project_id = ?")
            params.append(str(ensure_uuid(project_id)))
        if source_type is not None:
            where.append("source_type = ?")
            params.append(str(getattr(source_type, "value", source_type)))
        sql = "SELECT * FROM feedback"
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY created_at"
        if limit is not None:
            sql += f" LIMIT {int(limit)}"
        for row in store.query(sql, params):
            yield row_to_feedback(row)

    def delete_feedback(self, feedback_id: Any) -> None:
        self._read_store().execute("DELETE FROM feedback WHERE id = ?", (str(ensure_uuid(feedback_id)),))

    # -------------------------------------------------------------- datasets
    def create_dataset(
        self,
        dataset_name: str,
        *,
        description: Optional[str] = None,
        data_type: str = "kv",
        metadata: Optional[dict] = None,
        dataset_id: Any = None,
    ) -> Dataset:
        did = str(ensure_uuid(dataset_id))
        now = now_iso()
        with self.store.transaction() as conn:
            if conn.execute("SELECT 1 FROM datasets WHERE name = ?", (dataset_name,)).fetchone():
                raise ValueError(f"Dataset {dataset_name!r} already exists")
            conn.execute(
                "INSERT INTO datasets (id, name, description, data_type, metadata, created_at, modified_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (did, dataset_name, description, data_type, serde.dumps(metadata or {}), now, now),
            )
        return self.read_dataset(dataset_id=did)

    def read_dataset(self, dataset_name: Optional[str] = None, *, dataset_id: Any = None) -> Dataset:
        store = self.store
        base = (
            "SELECT d.*, (SELECT COUNT(*) FROM examples e WHERE e.dataset_id = d.id) AS example_count "
            "FROM datasets d WHERE "
        )
        if dataset_id is not None:
            row = store.query_one(base + "d.id = ?", (str(ensure_uuid(dataset_id)),))
        elif dataset_name is not None:
            row = store.query_one(base + "d.name = ?", (dataset_name,))
        else:
            raise ValueError("Pass dataset_name or dataset_id")
        if row is None:
            raise LookupError(f"Dataset {dataset_name or dataset_id} not found")
        return row_to_dataset(row)

    def has_dataset(self, dataset_name: Optional[str] = None, *, dataset_id: Any = None) -> bool:
        try:
            self.read_dataset(dataset_name, dataset_id=dataset_id)
            return True
        except LookupError:
            return False

    def list_datasets(self) -> list[Dataset]:
        return [row_to_dataset(r) for r in self.store.dataset_summaries()]

    def delete_dataset(self, *, dataset_name: Optional[str] = None, dataset_id: Any = None) -> None:
        dataset = self.read_dataset(dataset_name, dataset_id=dataset_id)
        with self.store.transaction() as conn:
            conn.execute("DELETE FROM examples WHERE dataset_id = ?", (str(dataset.id),))
            conn.execute("DELETE FROM datasets WHERE id = ?", (str(dataset.id),))

    def _resolve_dataset_id(self, dataset_id: Any, dataset_name: Optional[str]) -> str:
        if dataset_id is not None:
            return str(ensure_uuid(dataset_id))
        if dataset_name is not None:
            return str(self.read_dataset(dataset_name).id)
        raise ValueError("Pass dataset_id or dataset_name")

    @staticmethod
    def _example_metadata(metadata: Optional[dict], split: Any) -> dict:
        md = dict(metadata or {})
        if split is not None:
            md["dataset_split"] = [split] if isinstance(split, str) else list(split)
        return md

    def create_example(
        self,
        inputs: Optional[dict] = None,
        dataset_id: Any = None,
        dataset_name: Optional[str] = None,
        created_at: Optional[dt.datetime] = None,
        outputs: Optional[dict] = None,
        metadata: Optional[dict] = None,
        split: Union[str, list, None] = None,
        example_id: Any = None,
        source_run_id: Any = None,
    ) -> Example:
        did = self._resolve_dataset_id(dataset_id, dataset_name)
        eid = str(ensure_uuid(example_id))
        created = iso(created_at) or now_iso()
        with self.store.transaction() as conn:
            conn.execute(
                "INSERT INTO examples (id, dataset_id, inputs, outputs, metadata, source_run_id, created_at, "
                "modified_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    eid,
                    did,
                    serde.dumps(inputs or {}),
                    _to_json_or_none(outputs),
                    serde.dumps(self._example_metadata(metadata, split)),
                    _uuid_str(source_run_id),
                    created,
                    created,
                ),
            )
            conn.execute("UPDATE datasets SET modified_at = ? WHERE id = ?", (now_iso(), did))
        return self.read_example(eid)

    def create_examples(
        self,
        *,
        inputs: Optional[Sequence[dict]] = None,
        outputs: Optional[Sequence[Optional[dict]]] = None,
        metadata: Optional[Sequence[Optional[dict]]] = None,
        splits: Optional[Sequence[Any]] = None,
        ids: Optional[Sequence[Any]] = None,
        examples: Optional[Sequence[dict]] = None,
        dataset_id: Any = None,
        dataset_name: Optional[str] = None,
    ) -> list[Example]:
        """Create many examples, either from parallel lists or a list of example dicts."""
        did = self._resolve_dataset_id(dataset_id, dataset_name)
        items: list[dict] = []
        if examples is not None:
            items = [dict(e) for e in examples]
        elif inputs is not None:
            for i, inp in enumerate(inputs):
                items.append(
                    {
                        "inputs": inp,
                        "outputs": outputs[i] if outputs else None,
                        "metadata": metadata[i] if metadata else None,
                        "split": splits[i] if splits else None,
                        "id": ids[i] if ids else None,
                    }
                )
        created: list[str] = []
        base = dt.datetime.now(dt.timezone.utc)
        with self.store.transaction() as conn:
            for n, item in enumerate(items):
                eid = str(ensure_uuid(item.get("id")))
                # Microsecond offsets keep insertion order stable when sorting by created_at.
                stamp = iso(base + dt.timedelta(microseconds=n))
                conn.execute(
                    "INSERT INTO examples (id, dataset_id, inputs, outputs, metadata, source_run_id, created_at, "
                    "modified_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        eid,
                        did,
                        serde.dumps(item.get("inputs") or {}),
                        _to_json_or_none(item.get("outputs")),
                        serde.dumps(self._example_metadata(item.get("metadata"), item.get("split"))),
                        _uuid_str(item.get("source_run_id")),
                        stamp,
                        stamp,
                    ),
                )
                created.append(eid)
            conn.execute("UPDATE datasets SET modified_at = ? WHERE id = ?", (now_iso(), did))
        return [self.read_example(e) for e in created]

    def read_example(self, example_id: Any) -> Example:
        row = self.store.query_one("SELECT * FROM examples WHERE id = ?", (str(ensure_uuid(example_id)),))
        if row is None:
            raise LookupError(f"Example {example_id} not found")
        return row_to_example(row)

    def list_examples(
        self,
        dataset_id: Any = None,
        dataset_name: Optional[str] = None,
        *,
        example_ids: Optional[Sequence[Any]] = None,
        splits: Optional[Sequence[str]] = None,
        metadata: Optional[dict] = None,
        limit: Optional[int] = None,
    ) -> Iterator[Example]:
        where: list[str] = []
        params: list[Any] = []
        if dataset_id is not None or dataset_name is not None:
            where.append("dataset_id = ?")
            params.append(self._resolve_dataset_id(dataset_id, dataset_name))
        if example_ids is not None:
            ids = [str(ensure_uuid(e)) for e in example_ids] or [""]
            where.append(f"id IN ({','.join('?' for _ in ids)})")
            params += ids
        sql = "SELECT * FROM examples"
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY created_at, id"
        count = 0
        for row in self.store.query(sql, params):
            example = row_to_example(row)
            if splits is not None and not set(splits) & set(example.splits):
                continue
            if metadata and any(example.metadata.get(k) != v for k, v in metadata.items()):
                continue
            yield example
            count += 1
            if limit is not None and count >= limit:
                return

    def update_example(
        self,
        example_id: Any,
        *,
        inputs: Optional[dict] = None,
        outputs: Optional[dict] = None,
        metadata: Optional[dict] = None,
        split: Union[str, list, None] = None,
        dataset_id: Any = None,
    ) -> Example:
        example = self.read_example(example_id)
        md = dict(metadata) if metadata is not None else dict(example.metadata)
        if split is not None:
            md["dataset_split"] = [split] if isinstance(split, str) else list(split)
        now = now_iso()
        with self.store.transaction() as conn:
            conn.execute(
                "UPDATE examples SET inputs = ?, outputs = ?, metadata = ?, dataset_id = ?, modified_at = ? "
                "WHERE id = ?",
                (
                    serde.dumps(inputs if inputs is not None else example.inputs),
                    _to_json_or_none(outputs if outputs is not None else example.outputs),
                    serde.dumps(md),
                    str(ensure_uuid(dataset_id)) if dataset_id is not None else str(example.dataset_id),
                    now,
                    str(example.id),
                ),
            )
            conn.execute("UPDATE datasets SET modified_at = ? WHERE id = ?", (now, str(example.dataset_id)))
        return self.read_example(example.id)

    def delete_example(self, example_id: Any) -> None:
        self.store.execute("DELETE FROM examples WHERE id = ?", (str(ensure_uuid(example_id)),))

    # ----------------------------------------------------------------- prune
    def prune(self, older_than_days: float) -> dict:
        """Delete whole traces whose newest activity is older than ``older_than_days``."""
        if older_than_days < 0:
            raise ValueError("older_than_days must be >= 0")
        store = self._read_store()
        cutoff = iso(dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=older_than_days))
        traces = [
            r["trace_id"]
            for r in store.query(
                "SELECT trace_id FROM runs GROUP BY trace_id "
                "HAVING MAX(COALESCE(end_time, start_time)) < ?",
                (cutoff,),
            )
        ]
        runs_deleted = 0
        with store.transaction() as conn:
            for i in range(0, len(traces), 500):
                chunk = traces[i : i + 500]
                marks = ",".join("?" for _ in chunk)
                sub = f"SELECT id FROM runs WHERE trace_id IN ({marks})"
                conn.execute(f"DELETE FROM feedback WHERE run_id IN ({sub})", chunk)
                conn.execute(f"DELETE FROM attachments WHERE run_id IN ({sub})", chunk)
                runs_deleted += conn.execute(f"DELETE FROM runs WHERE trace_id IN ({marks})", chunk).rowcount
        store.connect().execute("PRAGMA wal_checkpoint(TRUNCATE)")
        return {"traces": len(traces), "runs": runs_deleted}

    # ------------------------------------------------------------ assessment
    def assess(self, target: Any, /, **kwargs: Any) -> Any:
        from langtrail.assessment import assess

        return assess(target, ledger=self, **kwargs)


__all__ = ["Ledger", "default_ledger", "runtime_info", "row_to_run"]

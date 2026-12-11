# Copyright 2026 Chris Lindeman
# SPDX-License-Identifier: Apache-2.0

"""``RunNode``: the in-memory, mutable run record built by capture code."""

from __future__ import annotations

import contextvars
import datetime as dt
import json
import logging
import uuid
from typing import TYPE_CHECKING, Any, Optional, Sequence, Union
from urllib.parse import quote, unquote

from langtrail import config
from langtrail.schemas import USAGE_KEYS, ensure_uuid

if TYPE_CHECKING:  # pragma: no cover
    from langtrail.ledger import Ledger

logger = logging.getLogger(__name__)

TRACE_HEADER = "langtrail"
BAGGAGE_HEADER = "baggage"
_OMIT_AUTO_OUTPUTS = "__omit_auto_outputs"
_SENTINEL = object()

# Set by ``ledger_context(memory_mode=...)``; ``None`` defers to LANGTRAIL_MEMORY_MODE.
_MEMORY_MODE: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar("_langtrail_memory_mode", default=None)


def memory_mode() -> str:
    """The memory mode for new root runs: the context value, else ``LANGTRAIL_MEMORY_MODE``, else ``tree``.

    ``tree`` keeps every run of a trace in memory under its root until the root
    is dropped. ``bounded`` releases each child run once its finished record
    has been serialized for the store; the stored ``parent_id``, ``trace_id``
    and ``order_key`` let the viewer rebuild the full tree.
    """
    value = _MEMORY_MODE.get()
    return value if value is not None else config.memory_mode_env()


def utc_now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def _as_utc(value: dt.datetime) -> dt.datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=dt.timezone.utc)
    return value.astimezone(dt.timezone.utc)


def _coerce_time(value: Any) -> Optional[dt.datetime]:
    if value is None:
        return None
    if isinstance(value, dt.datetime):
        return _as_utc(value)
    if isinstance(value, (int, float)):
        return dt.datetime.fromtimestamp(value, dt.timezone.utc)
    return _as_utc(dt.datetime.fromisoformat(str(value).replace("Z", "+00:00")))


def order_key_segment(start_time: dt.datetime, run_id: Union[uuid.UUID, str]) -> str:
    """One ``order_key`` segment: ``%Y%m%dT%H%M%S%fZ`` (UTC) + the canonical UUID."""
    return _as_utc(start_time).strftime("%Y%m%dT%H%M%S%fZ") + str(uuid.UUID(str(run_id)))


def parse_order_key(order_key: str) -> list[tuple[dt.datetime, uuid.UUID]]:
    """Split a ``order_key`` into ``(start_time, run_id)`` pairs, root first."""
    parts = []
    for part in order_key.strip().split("."):
        stamp, run_id = part[:-36], part[-36:]
        when = dt.datetime.strptime(stamp, "%Y%m%dT%H%M%S%fZ").replace(tzinfo=dt.timezone.utc)
        parts.append((when, uuid.UUID(run_id)))
    return parts


def validate_usage(usage: dict) -> dict:
    unknown = set(usage) - USAGE_KEYS
    if unknown:
        raise ValueError(
            f"Unknown usage keys: {sorted(unknown)}. Allowed: {sorted(USAGE_KEYS)}"
        )
    return usage


class RunNode:
    """A run and its children, built in memory and written to the local store.

    ``start_record()`` writes the start record; ``finish_record()`` writes the end record.
    """

    def __init__(
        self,
        name: Optional[str] = None,
        kind: str = "chain",
        *,
        id: Any = None,
        start_time: Any = None,
        end_time: Any = None,
        inputs: Optional[dict] = None,
        outputs: Optional[dict] = None,
        error: Optional[str] = None,
        events: Optional[list] = None,
        tags: Optional[list] = None,
        extra: Optional[dict] = None,
        spec: Optional[dict] = None,
        attachments: Optional[dict] = None,
        example_id: Any = None,
        parent: Optional["RunNode"] = None,
        parent_id: Any = None,
        parent_order_key: Optional[str] = None,
        trace_id: Any = None,
        order_key: Optional[str] = None,
        project: Optional[str] = None,
        project_id: Any = None,
        ledger: Optional["Ledger"] = None,
        allow_file_attachments: bool = False,
        metadata: Optional[dict] = None,
        retain_children: Optional[bool] = None,
        **_ignored: Any,
    ) -> None:
        if not name:
            if spec and spec.get("name"):
                name = spec["name"]
            elif spec and spec.get("id"):
                name = spec["id"][-1]
            else:
                name = "Unnamed"
        self.name: str = name
        self.kind: str = kind or "chain"
        self.id: uuid.UUID = ensure_uuid(id)  # type: ignore[assignment]
        self.start_time: dt.datetime = _coerce_time(start_time) or utc_now()
        self.end_time: Optional[dt.datetime] = _coerce_time(end_time)
        self.inputs: dict = inputs if inputs is not None else {}
        self.outputs: dict = outputs if outputs is not None else {}
        self.error: Optional[str] = error
        self.events: list = events if events is not None else []
        self.tags: list = list(tags) if tags is not None else []
        self.extra: dict = extra if extra is not None else {}
        if metadata:
            self.extra.setdefault("metadata", {}).update(metadata)
        self.spec: Optional[dict] = spec
        self.attachments: dict = attachments if attachments is not None else {}
        self.example_id: Optional[uuid.UUID] = ensure_uuid(
            example_id, accept_null=True
        )
        self.project: str = project or config.default_project()
        self.project_id: Optional[uuid.UUID] = ensure_uuid(project_id, accept_null=True)
        self.ledger: Optional["Ledger"] = ledger
        self.allow_file_attachments = allow_file_attachments
        self.children: list[RunNode] = []
        self.parent: Optional[RunNode] = parent
        # False in bounded memory mode: finished, written children are dropped
        # from ``children``. A trace has one mode, fixed when its root is created.
        if retain_children is None:
            retain_children = parent.retain_children if parent is not None else memory_mode() == "tree"
        self.retain_children: bool = retain_children

        if parent is not None:
            parent_id = parent.id
            parent_order_key = parent.order_key
            if trace_id is None:
                trace_id = parent.trace_id
        self.parent_id: Optional[uuid.UUID] = ensure_uuid(parent_id, accept_null=True)
        if trace_id is None:
            if parent_order_key:
                trace_id = parse_order_key(parent_order_key)[0][1]
            else:
                trace_id = self.id
        self.trace_id: uuid.UUID = ensure_uuid(trace_id)  # type: ignore[assignment]
        if order_key and order_key.strip():
            self.order_key: str = order_key.strip()
        else:
            segment = order_key_segment(self.start_time, self.id)
            self.order_key = f"{parent_order_key}.{segment}" if parent_order_key else segment

    # ------------------------------------------------------------------ props
    @property
    def metadata(self) -> dict:
        return self.extra.setdefault("metadata", {})

    def __repr__(self) -> str:
        return f"RunNode(id={self.id}, name={self.name!r}, kind={self.kind!r})"

    # -------------------------------------------------------------- children
    def child(
        self,
        name: str,
        kind: str = "chain",
        *,
        run_id: Any = None,
        spec: Optional[dict] = None,
        inputs: Optional[dict] = None,
        outputs: Optional[dict] = None,
        error: Optional[str] = None,
        example_id: Any = None,
        start_time: Any = None,
        end_time: Any = None,
        tags: Optional[list] = None,
        extra: Optional[dict] = None,
        attachments: Optional[dict] = None,
    ) -> "RunNode":
        child = RunNode(
            name=name,
            kind=kind,
            id=run_id,
            spec=spec if spec is not None else {"name": name},
            inputs=inputs,
            outputs=outputs,
            error=error,
            example_id=example_id,
            start_time=start_time,
            end_time=end_time,
            tags=tags,
            extra=extra,
            attachments=attachments,
            parent=self,
            project=self.project,
            ledger=self.ledger,
            allow_file_attachments=self.allow_file_attachments,
        )
        self.children.append(child)
        return child

    # -------------------------------------------------------------- mutators
    def add_tags(self, tags: Union[str, Sequence[str]]) -> None:
        if isinstance(tags, str):
            tags = [tags]
        self.tags.extend(tags)

    def add_metadata(self, metadata: dict) -> None:
        self.metadata.update(metadata)

    def add_inputs(self, inputs: dict) -> None:
        self.inputs.update(inputs)

    def add_outputs(self, outputs: dict) -> None:
        self.outputs.update(outputs)

    def add_event(self, events: Any) -> None:
        if isinstance(events, dict):
            self.events.append(events)
        elif isinstance(events, str):
            self.events.append({"name": "event", "time": utc_now().isoformat(), "message": events})
        else:
            self.events.extend(events)

    def set(
        self,
        *,
        inputs: Any = _SENTINEL,
        outputs: Any = _SENTINEL,
        tags: Any = _SENTINEL,
        metadata: Any = _SENTINEL,
        usage: Any = _SENTINEL,
    ) -> None:
        """Replace inputs/outputs/tags, merge metadata. Outputs set here win over auto outputs."""
        if tags is not _SENTINEL:
            self.tags = list(tags or [])
        if metadata is not _SENTINEL:
            self.metadata.update(metadata or {})
        if inputs is not _SENTINEL:
            self.inputs = dict(inputs) if inputs is not None else {}
        if outputs is not _SENTINEL:
            self.outputs = dict(outputs) if outputs is not None else {}
            self.extra[_OMIT_AUTO_OUTPUTS] = True
        if usage is not _SENTINEL:
            self.metadata["usage"] = validate_usage(dict(usage))

    def end(
        self,
        *,
        outputs: Optional[dict] = None,
        error: Optional[str] = None,
        end_time: Any = None,
        events: Optional[list] = None,
        metadata: Optional[dict] = None,
    ) -> None:
        self.end_time = _coerce_time(end_time) or utc_now()
        if outputs is not None and not self.extra.get(_OMIT_AUTO_OUTPUTS):
            if not self.outputs:
                self.outputs = outputs
            else:
                self.outputs.update(outputs)
        if error is not None:
            self.error = error
        if events is not None:
            self.add_event(events)
        if metadata is not None:
            self.add_metadata(metadata)

    # ------------------------------------------------------------ persistence
    def _get_ledger(self) -> "Ledger":
        if self.ledger is None:
            from langtrail.ledger import default_ledger

            self.ledger = default_ledger()
        return self.ledger

    def _extra_for_write(self) -> dict:
        return {k: v for k, v in self.extra.items() if k != _OMIT_AUTO_OUTPUTS}

    def _create_dict(self) -> dict:
        data = {
            "id": self.id,
            "name": self.name,
            "kind": self.kind,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "inputs": dict(self.inputs),
            "outputs": dict(self.outputs) if self.outputs else None,
            "error": self.error,
            "events": list(self.events),
            "tags": list(self.tags),
            "extra": self._extra_for_write(),
            "spec": self.spec,
            "example_id": self.example_id,
            "parent_id": self.parent_id,
            "trace_id": self.trace_id,
            "order_key": self.order_key,
            "project": self.project,
        }
        return {k: v for k, v in data.items() if v is not None}

    def start_record(self, exclude_children: bool = True) -> None:
        """Write the start record for this run (and its children unless excluded).

        A run that is already finished when it is written (one create record,
        as the vLLM and LiteLLM integrations do) is released from its parent
        afterwards in bounded memory mode.
        """
        ledger = self._get_ledger()
        try:
            ledger.create_run(
                **self._create_dict(),
                attachments=dict(self.attachments) if self.attachments else None,
                allow_file_attachments=self.allow_file_attachments,
            )
        finally:
            if self.end_time is not None:
                self._release_from_parent()
        if not exclude_children:
            for child in list(self.children):  # writing a child may release it from the list
                child.start_record(exclude_children=False)

    def finish_record(self, *, exclude_inputs: bool = False) -> None:
        """Write the end record (ending the run first if needed).

        In bounded memory mode the run is then released from its parent.
        """
        if self.end_time is None:
            self.end()
        ledger = self._get_ledger()
        try:
            ledger.update_run(
                self.id,
                name=self.name,
                inputs=None if exclude_inputs else dict(self.inputs),
                outputs=dict(self.outputs) if self.outputs is not None else None,
                error=self.error,
                parent_id=self.parent_id,
                project=self.project,
                example_id=self.example_id,
                end_time=self.end_time,
                order_key=self.order_key,
                trace_id=self.trace_id,
                events=list(self.events),
                tags=list(self.tags),
                extra=self._extra_for_write(),
                attachments=dict(self.attachments) if self.attachments else None,
                allow_file_attachments=self.allow_file_attachments,
            )
        finally:
            self._release_from_parent()

    def _release_from_parent(self) -> None:
        """Bounded memory mode: drop the references between this finished run and its parent.

        Called once the run's record has been serialized (the ledger serializes
        in the caller's thread before queueing), and also after a failed write,
        which is logged by the caller and never retried. ``parent_id``,
        ``trace_id`` and ``order_key`` stay on this run and on its stored row.
        """
        parent = self.parent
        if parent is None or parent.retain_children:
            return
        try:
            parent.children.remove(self)
        except ValueError:
            pass  # already released
        self.parent = None

    def wait(self) -> None:
        self._get_ledger().flush()

    # --------------------------------------------------------------- headers
    def to_headers(self) -> dict[str, str]:
        headers: dict[str, str] = {}
        if self.trace_id:
            headers[TRACE_HEADER] = self.order_key
        baggage = _Baggage(
            metadata=self.extra.get("metadata", {}),
            tags=self.tags,
            project=self.project,
        ).to_header()
        if baggage:
            headers[BAGGAGE_HEADER] = baggage
        return headers

    @classmethod
    def from_order_key(cls, order_key: str, **kwargs: Any) -> "RunNode":
        node = cls.from_headers({TRACE_HEADER: order_key}, **kwargs)
        assert node is not None
        return node

    @classmethod
    def from_headers(cls, headers: dict, **kwargs: Any) -> Optional["RunNode"]:
        """Build a placeholder for the remote parent described by ``headers``."""
        trace_value = None
        baggage_value = None
        for key, value in headers.items():
            k = key.decode() if isinstance(key, bytes) else str(key)
            v = value.decode() if isinstance(value, bytes) else value
            if k.lower() == TRACE_HEADER:
                trace_value = v
            elif k.lower() == BAGGAGE_HEADER:
                baggage_value = v
        if not trace_value:
            return None
        order_key = str(trace_value).strip()
        parsed = parse_order_key(order_key)
        init: dict[str, Any] = dict(kwargs)
        init["id"] = parsed[-1][1]
        init["trace_id"] = parsed[0][1]
        init["order_key"] = order_key
        if len(parsed) > 1:
            init["parent_id"] = parsed[-2][1]
        init.setdefault("start_time", utc_now())
        init.setdefault("kind", "chain")
        init.setdefault("name", "parent")
        baggage = _Baggage.from_header(baggage_value)
        if baggage.metadata or baggage.tags:
            extra = dict(init.get("extra") or {})
            metadata = dict(baggage.metadata)
            metadata.update(extra.get("metadata") or {})
            metadata.update(init.pop("metadata", None) or {})
            extra["metadata"] = metadata
            init["extra"] = extra
            init["tags"] = sorted(set(baggage.tags) | set(init.get("tags") or []))
        if baggage.project:
            init["project"] = baggage.project
        return cls(**init)


class _Baggage:
    def __init__(
        self,
        metadata: Optional[dict] = None,
        tags: Optional[list] = None,
        project: Optional[str] = None,
    ) -> None:
        self.metadata = metadata or {}
        self.tags = tags or []
        self.project = project

    @classmethod
    def from_header(cls, header: Optional[str]) -> "_Baggage":
        metadata: dict = {}
        tags: list = []
        project = None
        if header:
            try:
                for item in header.split(","):
                    key, value = item.split("=", 1)
                    key = key.strip()
                    if key == "langtrail-metadata":
                        metadata = json.loads(unquote(value))
                    elif key == "langtrail-tags":
                        tags = [t for t in unquote(value).split(",") if t]
                    elif key == "langtrail-project":
                        project = unquote(value)
            except Exception as exc:
                logger.warning("Could not parse baggage header %r: %s", header, exc)
        return cls(metadata=metadata, tags=tags, project=project)

    def to_header(self) -> str:
        items = []
        if self.metadata:
            from langtrail.serde import dumps

            items.append(f"langtrail-metadata={quote(dumps(self.metadata))}")
        if self.tags:
            items.append(f"langtrail-tags={quote(','.join(self.tags))}")
        if self.project:
            items.append(f"langtrail-project={quote(self.project)}")
        return ",".join(items)

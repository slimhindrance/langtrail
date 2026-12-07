# Copyright 2026 Chris Lindeman
# SPDX-License-Identifier: Apache-2.0

"""Record types read back from the local store, plus ``Attachment``."""

from __future__ import annotations

import dataclasses
import datetime as dt
import uuid
from pathlib import Path
from typing import Any, NamedTuple, Optional, Union

KINDS = ("tool", "chain", "llm", "retriever", "embedding", "prompt", "parser")

USAGE_KEYS = frozenset(
    {
        "input_tokens",
        "output_tokens",
        "total_tokens",
        "input_token_details",
        "output_token_details",
    }
)


class Attachment(NamedTuple):
    """A file attached to a run: ``(mime_type, data)`` where data is bytes or a Path."""

    mime_type: str
    data: Union[bytes, Path]


def parse_time(value: Any) -> Optional[dt.datetime]:
    if value is None or value == "":
        return None
    if isinstance(value, dt.datetime):
        return value if value.tzinfo else value.replace(tzinfo=dt.timezone.utc)
    parsed = dt.datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=dt.timezone.utc)
    return parsed


def _uuid(value: Any) -> Optional[uuid.UUID]:
    if value is None or value == "":
        return None
    return value if isinstance(value, uuid.UUID) else uuid.UUID(str(value))


@dataclasses.dataclass
class Run:
    id: uuid.UUID
    name: str
    kind: str
    start_time: dt.datetime
    trace_id: uuid.UUID
    order_key: str
    end_time: Optional[dt.datetime] = None
    inputs: dict = dataclasses.field(default_factory=dict)
    outputs: Optional[dict] = None
    error: Optional[str] = None
    events: list = dataclasses.field(default_factory=list)
    tags: list = dataclasses.field(default_factory=list)
    extra: dict = dataclasses.field(default_factory=dict)
    spec: Optional[dict] = None
    example_id: Optional[uuid.UUID] = None
    parent_id: Optional[uuid.UUID] = None
    project_id: Optional[uuid.UUID] = None
    project: Optional[str] = None
    children: list = dataclasses.field(default_factory=list)
    attachments: dict = dataclasses.field(default_factory=dict)

    @property
    def metadata(self) -> dict:
        return self.extra.setdefault("metadata", {})

    @property
    def usage(self) -> Optional[dict]:
        return (self.extra.get("metadata") or {}).get("usage")

    @property
    def status(self) -> str:
        if self.error:
            return "error"
        return "success" if self.end_time else "pending"

    @property
    def latency(self) -> Optional[float]:
        if self.end_time is None:
            return None
        return (self.end_time - self.start_time).total_seconds()

    def __repr__(self) -> str:
        return f"Run(id={self.id}, name={self.name!r}, kind={self.kind!r}, status={self.status!r})"


@dataclasses.dataclass
class Example:
    id: uuid.UUID
    dataset_id: uuid.UUID
    inputs: dict = dataclasses.field(default_factory=dict)
    outputs: Optional[dict] = None
    metadata: dict = dataclasses.field(default_factory=dict)
    created_at: Optional[dt.datetime] = None
    modified_at: Optional[dt.datetime] = None
    source_run_id: Optional[uuid.UUID] = None
    attachments: dict = dataclasses.field(default_factory=dict)

    @property
    def splits(self) -> list:
        split = self.metadata.get("dataset_split") or ["base"]
        return [split] if isinstance(split, str) else list(split)


@dataclasses.dataclass
class Dataset:
    id: uuid.UUID
    name: str
    description: Optional[str] = None
    data_type: Optional[str] = "kv"
    metadata: dict = dataclasses.field(default_factory=dict)
    created_at: Optional[dt.datetime] = None
    modified_at: Optional[dt.datetime] = None
    example_count: Optional[int] = None


@dataclasses.dataclass
class Project:
    """A project groups runs. An assessment is a project with ``dataset_id`` set."""

    id: uuid.UUID
    name: str
    description: Optional[str] = None
    dataset_id: Optional[uuid.UUID] = None
    metadata: dict = dataclasses.field(default_factory=dict)
    start_time: Optional[dt.datetime] = None
    end_time: Optional[dt.datetime] = None


@dataclasses.dataclass
class Feedback:
    id: uuid.UUID
    key: str
    run_id: Optional[uuid.UUID] = None
    trace_id: Optional[uuid.UUID] = None
    project_id: Optional[uuid.UUID] = None
    score: Optional[Union[bool, int, float]] = None
    value: Any = None
    comment: Optional[str] = None
    correction: Any = None
    source_type: str = "api"
    source_info: dict = dataclasses.field(default_factory=dict)
    source_run_id: Optional[uuid.UUID] = None
    feedback_config: Optional[dict] = None
    comparative_assessment_id: Optional[uuid.UUID] = None
    feedback_group_id: Optional[uuid.UUID] = None
    extra: Optional[dict] = None
    error: bool = False
    created_at: Optional[dt.datetime] = None
    modified_at: Optional[dt.datetime] = None


def ensure_uuid(value: Any, *, accept_null: bool = False) -> Optional[uuid.UUID]:
    if value is None:
        return None if accept_null else uuid.uuid4()
    try:
        return _uuid(value)
    except (ValueError, AttributeError, TypeError) as exc:
        raise ValueError(f"Invalid UUID: {value!r}") from exc

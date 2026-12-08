# Copyright 2026 Chris Lindeman
# SPDX-License-Identifier: Apache-2.0

"""``assess()``: run a target over a dataset, score it, and record an assessment."""

from __future__ import annotations

import datetime as dt
import inspect
import logging
import random
import threading
import uuid
from typing import Any, Callable, Iterable, Iterator, Optional, Sequence

from lindeman_trace.ledger import Ledger, default_ledger, runtime_info
from lindeman_trace.assessment.scorer import (
    Score,
    Scorer,
    as_scorer,
    coerce_results,
    normalize_summary_scorer,
)
from lindeman_trace.capture import ContextPool, is_recorded_function, record, ledger_context
from lindeman_trace.run_node import RunNode
from lindeman_trace.schemas import Dataset, Example, Project, Run

logger = logging.getLogger(__name__)

SCORERS_PROJECT = "scorers"

_ADJECTIVES = (
    "amber", "bold", "brisk", "calm", "clever", "crisp", "dapper", "eager", "fair", "gentle", "glad", "grand",
    "keen", "kind", "lively", "lucid", "merry", "nimble", "plain", "proud", "quiet", "rapid", "ready", "sharp",
    "shy", "solid", "steady", "sunny", "swift", "tidy", "vivid", "warm", "wise", "witty", "young", "zesty",
)
_NOUNS = (
    "anchor", "badger", "beacon", "bridge", "canyon", "cedar", "comet", "delta", "ember", "falcon", "fjord",
    "garden", "harbor", "heron", "island", "lantern", "ledger", "maple", "meadow", "otter", "pebble", "pine",
    "prairie", "quartz", "raven", "river", "sparrow", "summit", "thistle", "tide", "valley", "willow",
)


def random_name() -> str:
    return f"{random.choice(_ADJECTIVES)}-{random.choice(_NOUNS)}-{random.randint(1, 100)}"


def node_to_run(node: RunNode, project: Optional[Project] = None) -> Run:
    return Run(
        id=node.id,
        name=node.name,
        kind=node.kind,
        start_time=node.start_time,
        end_time=node.end_time,
        trace_id=node.trace_id,
        order_key=node.order_key,
        inputs=dict(node.inputs),
        outputs=dict(node.outputs) if node.outputs is not None else None,
        error=node.error,
        events=list(node.events),
        tags=list(node.tags),
        extra=dict(node.extra),
        spec=node.spec,
        example_id=node.example_id,
        parent_id=node.parent_id,
        project_id=project.id if project else node.project_id,
        project=project.name if project else node.project,
    )


def _looks_like_uuid(value: str) -> bool:
    try:
        uuid.UUID(value)
        return True
    except ValueError:
        return False


def _resolve_data(data: Any, ledger: Ledger, assessment_name: str) -> tuple[Dataset, list[Example]]:
    if data is None:
        raise ValueError("assess() needs data: a dataset name or id, a Dataset, or a list of examples")
    if isinstance(data, Dataset):
        dataset = ledger.read_dataset(dataset_id=data.id)
    elif isinstance(data, uuid.UUID) or (isinstance(data, str) and _looks_like_uuid(data)):
        dataset = ledger.read_dataset(dataset_id=data)
    elif isinstance(data, str):
        dataset = ledger.read_dataset(data)
    else:
        items = list(data)
        if not items:
            raise ValueError("data is empty")
        if all(isinstance(i, Example) for i in items):
            return ledger.read_dataset(dataset_id=items[0].dataset_id), items
        dataset = ledger.create_dataset(
            f"{assessment_name}-data", description=f"Examples passed inline to assess() for {assessment_name}"
        )
        rows = []
        for item in items:
            if isinstance(item, Example):
                rows.append({"inputs": item.inputs, "outputs": item.outputs, "metadata": item.metadata})
            elif isinstance(item, dict) and "inputs" in item:
                rows.append(
                    {"inputs": item["inputs"], "outputs": item.get("outputs"), "metadata": item.get("metadata"), "split": item.get("split")}
                )
            elif isinstance(item, dict):
                rows.append({"inputs": item})
            else:
                raise TypeError(f"Unsupported example: {item!r}")
        return dataset, ledger.create_examples(examples=rows, dataset_id=dataset.id)
    return dataset, list(ledger.list_examples(dataset_id=dataset.id))


def _target_args(target: Callable, example: Example) -> list:
    try:
        params = list(inspect.signature(target).parameters.values())
    except (TypeError, ValueError):
        return [example.inputs]
    positional = [
        p
        for p in params
        if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) and p.default is inspect.Parameter.empty
    ]
    names = ("inputs", "attachments", "metadata")
    if positional and len(positional) <= 3 and all(p.name in names for p in positional):
        values = {"inputs": example.inputs, "attachments": example.attachments or {}, "metadata": example.metadata}
        return [values[p.name] for p in positional]
    return [example.inputs]


def _create_assessment(
    ledger: Ledger,
    *,
    name: str,
    explicit: bool,
    dataset: Dataset,
    description: Optional[str],
    metadata: dict,
) -> Project:
    candidate = name
    for _ in range(10):
        try:
            return ledger.create_project(
                candidate, description=description, dataset_id=dataset.id, metadata=metadata
            )
        except ValueError:
            if explicit:
                raise
            candidate = f"{name}-{uuid.uuid4().hex[:6]}"
    raise RuntimeError(f"Could not find a free assessment name starting with {name!r}")


class AssessmentResults:
    """Rows of ``{"run", "example", "scores": {"results": [...]}}`` in example order."""

    def __init__(self, assessment: Optional[Project] = None) -> None:
        self.assessment = assessment
        self._rows: list[dict] = []
        self._summary: dict = {"results": []}
        self._done = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._error: Optional[BaseException] = None

    @property
    def assessment_name(self) -> str:
        return self.assessment.name if self.assessment else ""

    @property
    def summary_scores(self) -> dict:
        self.wait()
        return self._summary

    def wait(self) -> None:
        self._done.wait()
        if self._error is not None:
            raise self._error

    def __iter__(self) -> Iterator[dict]:
        self.wait()
        return iter(list(self._rows))

    def __len__(self) -> int:
        self.wait()
        return len(self._rows)

    def __repr__(self) -> str:
        return f"<AssessmentResults {self.assessment_name!r}>"

    def to_rows(self) -> list[dict]:
        """Flat rows: ``inputs.*``, ``outputs.*``, ``expected.*``, ``feedback.*``, timing and ids."""
        flat = []
        for row in self:
            run: Run = row["run"]
            example: Example = row["example"]
            item: dict[str, Any] = {}
            for k, v in (example.inputs or {}).items():
                item[f"inputs.{k}"] = v
            for k, v in (run.outputs or {}).items():
                item[f"outputs.{k}"] = v
            item["error"] = run.error
            for k, v in (example.outputs or {}).items():
                item[f"expected.{k}"] = v
            for res in row["scores"]["results"]:
                item[f"feedback.{res.key}"] = res.score if res.score is not None else res.value
            item["execution_time"] = run.latency
            item["example_id"] = str(run.example_id)
            item["id"] = str(run.id)
            flat.append(item)
        return flat

    def to_pandas(self) -> Any:
        import pandas  # optional

        return pandas.DataFrame(self.to_rows())


def _log_feedback(ledger: Ledger, run: Run, results: list[Score]) -> None:
    for res in results:
        ledger.create_feedback(
            res.target_run_id or run.id,
            res.key,
            score=res.score,
            value=res.value,
            comment=res.comment,
            correction=res.correction,
            trace_id=run.trace_id,
            source_info=dict(res.scorer_info or {}),
            source_type="model",
            source_run_id=res.source_run_id,
            feedback_config=res.feedback_config,
            extra=res.extra,
            error=bool((res.extra or {}).get("error")),
        )


def _score_row(
    scorer: Scorer, run: Run, example: Example, ledger: Ledger, assessment: Project
) -> list[Score]:
    scorer_run_id = uuid.uuid4()
    context = {
        "assessment": assessment.name,
        "example_id": str(example.id),
        "target_run_id": str(run.id),
    }
    try:
        with ledger_context(project=SCORERS_PROJECT, parent=False, enabled=True, ledger=ledger, metadata=context):
            results = scorer.results_for(run, example, scorer_run_id)
    except Exception as exc:
        logger.warning("lindeman-trace: scorer %r failed on example %s: %r", scorer.name, example.id, exc)
        results = [
            Score(
                key=scorer.name, source_run_id=scorer_run_id, comment=repr(exc), extra={"error": True}
            )
        ]
    _log_feedback(ledger, run, results)
    return results


def assess(
    target: Callable,
    /,
    data: Any = None,
    scorers: Optional[Sequence[Any]] = None,
    summary_scorers: Optional[Sequence[Callable]] = None,
    metadata: Optional[dict] = None,
    assessment_prefix: Optional[str] = None,
    description: Optional[str] = None,
    max_concurrency: Optional[int] = 0,
    num_repetitions: int = 1,
    ledger: Optional[Ledger] = None,
    blocking: bool = True,
    assessment: Optional[str] = None,
) -> AssessmentResults:
    """Run ``target`` on every example (``num_repetitions`` times), score each run, record an assessment.

    ``max_concurrency=0`` runs rows sequentially; ``None`` uses the thread pool
    default; ``n`` uses ``n`` threads. Rows come back in example order.
    """
    if not callable(target):
        raise TypeError("target must be callable (re-scoring stored assessments is not supported)")
    if inspect.iscoroutinefunction(target) or inspect.iscoroutinefunction(getattr(target, "__wrapped__", None)):
        raise TypeError("Async targets are not supported; wrap the coroutine in a sync function")
    if assessment and assessment_prefix:
        raise ValueError("Pass assessment or assessment_prefix, not both")
    if num_repetitions < 1:
        raise ValueError("num_repetitions must be >= 1")
    ledger = ledger or default_ledger()
    name = assessment or (f"{assessment_prefix}-{uuid.uuid4().hex[:8]}" if assessment_prefix else random_name())
    dataset, examples = _resolve_data(data, ledger, name)
    project_metadata = dict(metadata or {})
    project_metadata["num_repetitions"] = num_repetitions
    runtime = runtime_info()
    if runtime.get("git_commit"):
        project_metadata.setdefault("git", {"commit": runtime["git_commit"], "branch": runtime.get("git_branch")})
    project = _create_assessment(
        ledger, name=name, explicit=bool(assessment), dataset=dataset, description=description, metadata=project_metadata
    )
    row_scorers = [as_scorer(e) for e in scorers or []]
    traced_target = target if is_recorded_function(target) else record(name="Target")(target)
    results = AssessmentResults(project)
    work = [(example, rep) for rep in range(num_repetitions) for example in examples]

    def run_row(example: Example, repetition: int) -> dict:
        holder: dict[str, RunNode] = {}
        example_version = (example.modified_at or example.created_at or dt.datetime.now(dt.timezone.utc)).isoformat()
        extra = {
            "run_id": uuid.uuid4(),
            "example_id": example.id,
            "metadata": {"example_version": example_version, "repetition": repetition, "assessment": project.name},
            "on_end": lambda node: holder.setdefault("run", node),
        }
        with ledger_context(project=project.name, parent=False, enabled=True, ledger=ledger):
            try:
                traced_target(*_target_args(target, example), lindeman_trace_extra=extra)
            except Exception as exc:
                logger.warning("lindeman-trace: target failed on example %s: %r", example.id, exc)
        node = holder.get("run")
        if node is None:  # pragma: no cover - only if recording itself failed
            node = RunNode(name="Target", example_id=example.id, project=project.name)
            node.end(error="target produced no run")
        run = node_to_run(node, project)
        row_results: list[Score] = []
        for scorer in row_scorers:
            row_results += _score_row(scorer, run, example, ledger, project)
        return {"run": run, "example": example, "scores": {"results": row_results}}

    def execute() -> None:
        try:
            if max_concurrency == 0:
                rows = [run_row(ex, rep) for ex, rep in work]
            else:
                with ContextPool(max_workers=max_concurrency) as pool:
                    futures = [pool.submit(run_row, ex, rep) for ex, rep in work]
                    rows = [f.result() for f in futures]
            results._rows = rows
            results._summary = {"results": _run_summary(summary_scorers or [], rows, ledger, project)}
            versions = [e.modified_at or e.created_at for e in examples if (e.modified_at or e.created_at)]
            splits = sorted({s for e in examples for s in e.splits})
            ledger.update_project(
                project.id,
                metadata={
                    "dataset_version": max(versions).isoformat() if versions else None,
                    "dataset_splits": splits,
                    "num_repetitions": num_repetitions,
                },
                end_time=dt.datetime.now(dt.timezone.utc),
            )
            ledger.flush()
        except BaseException as exc:  # surfaced by wait()
            results._error = exc
        finally:
            results._done.set()

    if blocking:
        execute()
        results.wait()
    else:
        results._thread = threading.Thread(target=execute, name="lindeman-trace-assess", daemon=True)
        results._thread.start()
    return results


def _run_summary(
    summary_scorers: Iterable[Callable], rows: list[dict], ledger: Ledger, project: Project
) -> list[Score]:
    runs = [r["run"] for r in rows]
    examples = [r["example"] for r in rows]
    out: list[Score] = []
    for func in summary_scorers:
        fn_name = getattr(func, "__name__", type(func).__name__)
        source_run_id = uuid.uuid4()
        try:
            normalized = normalize_summary_scorer(func)

            def _summary(runs: list, examples: list, _fn: Callable = normalized) -> Any:
                return _fn(runs, examples)

            traced = record(
                name=fn_name,
                transform_inputs=lambda d: {
                    "runs": f"Runs[] (Length={len(d.get('runs') or [])})",
                    "examples": f"Examples[] (Length={len(d.get('examples') or [])})",
                },
            )(_summary)
            with ledger_context(
                project=SCORERS_PROJECT, parent=False, enabled=True, ledger=ledger, metadata={"assessment": project.name}
            ):
                raw = traced(runs, examples, lindeman_trace_extra={"run_id": source_run_id})
            results = coerce_results(raw, fn_name, source_run_id)
        except Exception as exc:
            logger.warning("lindeman-trace: summary scorer %r failed: %r", fn_name, exc)
            results = [Score(key=fn_name, source_run_id=source_run_id, comment=repr(exc), extra={"error": True})]
        for res in results:
            ledger.create_feedback(
                None,
                res.key,
                score=res.score,
                value=res.value,
                comment=res.comment,
                correction=res.correction,
                project_id=project.id,
                source_info=dict(res.scorer_info or {}),
                source_type="model",
                source_run_id=res.source_run_id,
                feedback_config=res.feedback_config,
                extra=res.extra,
                error=bool((res.extra or {}).get("error")),
            )
        out += results
    return out


__all__ = ["AssessmentResults", "assess", "random_name", "node_to_run"]


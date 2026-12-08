# Copyright 2026 Chris Lindeman
# SPDX-License-Identifier: Apache-2.0

"""Scorer types, signature normalization and result coercion."""

from __future__ import annotations

import dataclasses
import inspect
import uuid
from typing import Any, Callable, Optional, TypedDict, Union

from lindeman_trace.capture import record
from lindeman_trace.schemas import Example, Run

SCORE_TYPE = Union[bool, int, float, None]

ROW_ARGS = ("run", "example", "inputs", "outputs", "expected_outputs", "attachments")
SUMMARY_ARGS = ("runs", "examples", "inputs", "outputs", "expected_outputs")


@dataclasses.dataclass
class Score:
    """One metric produced by a scorer. Becomes one feedback record."""

    key: str
    score: SCORE_TYPE = None
    value: Any = None
    comment: Optional[str] = None
    correction: Optional[dict] = None
    scorer_info: dict = dataclasses.field(default_factory=dict)
    feedback_config: Optional[dict] = None
    source_run_id: Optional[uuid.UUID] = None
    target_run_id: Optional[uuid.UUID] = None
    extra: Optional[dict] = None

    def __post_init__(self) -> None:
        if self.score is not None and not isinstance(self.score, (bool, int, float)):
            raise TypeError(f"score must be bool, int, float or None; got {type(self.score).__name__}")


class Scores(TypedDict, total=False):
    """Several metrics returned at once: ``{"results": [Score, ...]}``."""

    results: list


def _result_from_dict(data: dict, default_key: str, source_run_id: Optional[uuid.UUID]) -> Score:
    data = dict(data)
    if "comment" not in data and "reasoning" in data:
        data["comment"] = data.pop("reasoning")
    if not any(k in data for k in ("score", "value", "comment")):
        raise ValueError(f"Scorer result must contain 'score', 'value' or 'comment': {data!r}")
    fields = {f.name for f in dataclasses.fields(Score)}
    kwargs = {k: v for k, v in data.items() if k in fields}
    kwargs.setdefault("key", default_key)
    kwargs.setdefault("source_run_id", source_run_id)
    if kwargs.get("source_run_id") is None:
        kwargs["source_run_id"] = source_run_id
    return Score(**kwargs)


def coerce_results(result: Any, default_key: str, source_run_id: Optional[uuid.UUID] = None) -> list[Score]:
    """Turn whatever a scorer returned into a list of :class:`Score`."""
    if isinstance(result, Score):
        if result.source_run_id is None:
            result.source_run_id = source_run_id
        return [result]
    if isinstance(result, bool) or isinstance(result, (int, float)):
        return [Score(key=default_key, score=result, source_run_id=source_run_id)]
    if isinstance(result, str):
        return [Score(key=default_key, value=result, source_run_id=source_run_id)]
    if isinstance(result, list) and result and all(isinstance(r, (dict, Score)) for r in result):
        result = {"results": result}
    if isinstance(result, dict) and "results" in result:
        out: list[Score] = []
        for item in result["results"]:
            if isinstance(item, Score):
                out += coerce_results(item, default_key, source_run_id)
            elif isinstance(item, dict):
                if "key" not in item:
                    raise ValueError("Each item in 'results' needs its own 'key'")
                out.append(_result_from_dict(item, default_key, source_run_id))
            else:
                raise ValueError(f"Unsupported item in results: {item!r}")
        return out
    if isinstance(result, dict) and result:
        return [_result_from_dict(result, default_key, source_run_id)]
    raise ValueError(f"Scorer returned an unsupported value: {result!r}")


def _params(func: Callable) -> list[inspect.Parameter]:
    return [
        p
        for p in inspect.signature(func).parameters.values()
        if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
    ]


def _call_by_names(func: Callable, params: list[inspect.Parameter], values: dict) -> Any:
    args, kwargs = [], {}
    for p in params:
        if p.name not in values:
            continue
        if p.kind is p.POSITIONAL_ONLY:
            args.append(values[p.name])
        else:
            kwargs[p.name] = values[p.name]
    return func(*args, **kwargs)


def normalize_row_scorer(func: Callable) -> Callable[[Run, Optional[Example]], Any]:
    """Accept ``(run, example)`` or any subset of ``run, example, inputs, outputs, expected_outputs, attachments``."""
    params = _params(func)
    names = [p.name for p in params]
    required = [p for p in params if p.default is inspect.Parameter.empty]
    supported = [n for n in names if n in ROW_ARGS]
    if supported and all(p.name in ROW_ARGS for p in required):

        def call(run: Run, example: Optional[Example]) -> Any:
            values = {
                "run": run,
                "example": example,
                "inputs": (example.inputs if example is not None else None) or {},
                "outputs": run.outputs or {},
                "expected_outputs": (example.outputs if example is not None else None) or {},
                "attachments": (example.attachments if example is not None else None) or {},
            }
            return _call_by_names(func, params, values)

        return call
    if len(required) == 2:
        return lambda run, example: func(run, example)
    raise ValueError(
        f"Scorer {getattr(func, '__name__', func)!r} must accept (run, example) or named arguments from {ROW_ARGS}"
    )


def normalize_summary_scorer(func: Callable) -> Callable[[list, list], Any]:
    params = _params(func)
    required = [p for p in params if p.default is inspect.Parameter.empty]
    supported = [p.name for p in params if p.name in SUMMARY_ARGS]
    if supported and all(p.name in SUMMARY_ARGS for p in required):

        def call(runs: list, examples: list) -> Any:
            values = {
                "runs": runs,
                "examples": examples,
                "inputs": [e.inputs for e in examples],
                "outputs": [r.outputs or {} for r in runs],
                "expected_outputs": [e.outputs or {} for e in examples],
            }
            return _call_by_names(func, params, values)

        return call
    if len(required) == 2:
        return lambda runs, examples: func(runs, examples)
    raise ValueError(f"Summary scorer must accept (runs, examples) or named arguments from {SUMMARY_ARGS}")


def _repr_input(value: Any) -> Any:
    if isinstance(value, (Run, Example)):
        return repr(value)[:10000]
    return value


class Scorer:
    """Base class: implement ``score_run(run, example=None, scorer_run_id=None)``."""

    name: str = "scorer"

    def score_run(
        self, run: Run, example: Optional[Example] = None, scorer_run_id: Optional[uuid.UUID] = None
    ) -> Union[Score, Scores, list]:
        raise NotImplementedError

    def results_for(
        self, run: Run, example: Optional[Example], scorer_run_id: uuid.UUID
    ) -> list[Score]:
        return coerce_results(self.score_run(run, example, scorer_run_id), self.name, scorer_run_id)


class FunctionScorer(Scorer):
    """Wraps a plain function as a traced scorer; its run id is the feedback ``source_run_id``."""

    def __init__(self, func: Callable, name: Optional[str] = None) -> None:
        if inspect.iscoroutinefunction(func):
            raise TypeError("Async scorers are not supported by assess(); use a sync function")
        self.func = func
        self.name = name or getattr(func, "__name__", type(func).__name__)
        normalized = normalize_row_scorer(func)

        def _scorer(run: Run, example: Optional[Example]) -> Any:
            return normalized(run, example)

        self._traced = record(
            name=self.name,
            transform_inputs=lambda d: {k: _repr_input(v) for k, v in d.items()},
        )(_scorer)

    def score_run(
        self, run: Run, example: Optional[Example] = None, scorer_run_id: Optional[uuid.UUID] = None
    ) -> Any:
        scorer_run_id = scorer_run_id or uuid.uuid4()
        extra = {
            "run_id": scorer_run_id,
            "metadata": {"target_run_id": str(run.id), "assessment": run.project},
        }
        return self._traced(run, example, lindeman_trace_extra=extra)

    def __call__(self, run: Run, example: Optional[Example] = None) -> Any:
        return self.score_run(run, example)


def scorer(func: Callable) -> FunctionScorer:
    """Decorator: make a function into a :class:`Scorer`."""
    return FunctionScorer(func)


def as_scorer(scorer: Any) -> Scorer:
    if isinstance(scorer, Scorer):
        return scorer
    if callable(scorer):
        return FunctionScorer(scorer)
    raise TypeError(f"Not a scorer: {scorer!r}")

# Copyright 2026 Chris Lindeman
# SPDX-License-Identifier: Apache-2.0

"""Capture: context propagation, ``@record``, ``step()`` and recorded streams."""

from __future__ import annotations

import asyncio
import collections.abc
import contextlib
import contextvars
import dataclasses
import functools
import inspect
import logging
import os
import traceback
import typing
import uuid
import warnings
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Generator, Iterator, Mapping, Optional, Sequence, Union

from langtrail import config
from langtrail.run_node import _MEMORY_MODE, RunNode, utc_now
from langtrail.schemas import KINDS, USAGE_KEYS, Attachment

logger = logging.getLogger(__name__)

_PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__)) + os.sep

_PARENT_RUN: contextvars.ContextVar[Optional[RunNode]] = contextvars.ContextVar(
    "_langtrail_parent_run_node", default=None
)
_PROJECT: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar("_langtrail_project", default=None)
_TAGS: contextvars.ContextVar[Optional[list]] = contextvars.ContextVar("_langtrail_tags", default=None)
_METADATA: contextvars.ContextVar[Optional[dict]] = contextvars.ContextVar("_langtrail_metadata", default=None)
_TRACING_ENABLED: contextvars.ContextVar[Union[bool, str, None]] = contextvars.ContextVar(
    "_langtrail_tracing_enabled", default=None
)
_LEDGER: contextvars.ContextVar[Any] = contextvars.ContextVar("_langtrail_ledger", default=None)

_CONTEXT_KEYS: dict[str, contextvars.ContextVar] = {
    "parent": _PARENT_RUN,
    "project": _PROJECT,
    "tags": _TAGS,
    "metadata": _METADATA,
    "enabled": _TRACING_ENABLED,
    "ledger": _LEDGER,
    "memory_mode": _MEMORY_MODE,
}

_NO_OUTPUT = object()

# Integrations (e.g. LangChain) register callables that return the run their
# framework is currently executing, so langtrail runs nest under it.
_EXTERNAL_PARENT_HOOKS: list[Callable[[], Optional[RunNode]]] = []


def register_parent_hook(hook: Callable[[], Optional[RunNode]]) -> None:
    if hook not in _EXTERNAL_PARENT_HOOKS:
        _EXTERNAL_PARENT_HOOKS.append(hook)


def _deepest_parent(current: Optional[RunNode]) -> Optional[RunNode]:
    """The context run, or a deeper run reported by an integration hook."""
    for hook in _EXTERNAL_PARENT_HOOKS:
        try:
            candidate = hook()
        except Exception as exc:  # pragma: no cover - defensive
            logger.debug("langtrail: parent hook failed: %r", exc)
            continue
        if candidate is None:
            continue
        if current is None or candidate.order_key.startswith(current.order_key + "."):
            return candidate
    return current
_EXTRA_KWARGS = ("langtrail_extra",)


# --------------------------------------------------------------------- context
def current_run() -> Optional[RunNode]:
    """The run currently executing in this context, if any."""
    return _PARENT_RUN.get()


def current_context(context: Optional[contextvars.Context] = None) -> dict[str, Any]:
    if context is None:
        return {key: var.get() for key, var in _CONTEXT_KEYS.items()}
    return {key: context.get(var) for key, var in _CONTEXT_KEYS.items()}


def _set_context(values: Optional[dict] = None) -> None:
    if values is None:
        for var in _CONTEXT_KEYS.values():
            var.set(None)
        return
    for key, value in values.items():
        var = _CONTEXT_KEYS.get(key)
        if var is not None:
            var.set(value)


def recording_enabled(context: Optional[dict] = None) -> Union[bool, str]:
    """``True``, ``False`` or ``"local"``: context value, then mid-trace, then ``LANGTRAIL_TRACING``."""
    ctx = context if context is not None else current_context()
    if ctx.get("enabled") is not None:
        return ctx["enabled"]
    if ctx.get("parent") is not None:
        return True
    return config.tracing_env_enabled()


def _resolve_parent(parent: Any) -> Optional[RunNode]:
    if parent is None or parent is False or parent == "ignore":
        return None
    if isinstance(parent, RunNode):
        return parent
    if isinstance(parent, Mapping):
        return RunNode.from_headers(dict(parent))
    if isinstance(parent, str):
        return RunNode.from_order_key(parent)
    raise TypeError(f"Unsupported parent: {type(parent).__name__}")


@contextlib.contextmanager
def ledger_context(
    *,
    project: Optional[str] = None,
    tags: Optional[list] = None,
    metadata: Optional[dict] = None,
    parent: Any = None,
    enabled: Union[bool, str, None] = None,
    ledger: Any = None,
    memory_mode: Optional[str] = None,
    **kwargs: Any,
) -> Generator[None, None, None]:
    """Set the tracing context for a block; everything is restored on exit.

    ``memory_mode="bounded"`` releases each finished child run once its record
    is serialized for the store, so a long trace keeps only its unfinished
    runs in memory; ``"tree"`` (the default, also ``LANGTRAIL_MEMORY_MODE``)
    keeps the whole tree under its root. The mode applies to traces whose
    root starts inside the block.
    """
    if kwargs:
        warnings.warn(f"Unrecognized ledger_context arguments: {sorted(kwargs)}", DeprecationWarning, stacklevel=3)
    if memory_mode is not None and memory_mode not in config.MEMORY_MODES:
        raise ValueError(f"memory_mode must be one of {config.MEMORY_MODES}, got {memory_mode!r}")
    current = current_context()
    if parent is False:
        parent_run = None
    elif parent is None:
        parent_run = current["parent"]
    else:
        parent_run = _resolve_parent(parent)
    if parent_run is not None:
        tags = sorted(set(tags or []) | set(parent_run.tags or []))
        metadata = {**parent_run.metadata, **(metadata or {})}
    enabled = enabled if enabled is not None else current["enabled"]
    _set_context(
        {
            "parent": parent_run,
            "project": project,
            "tags": tags,
            "metadata": metadata,
            "enabled": enabled,
            "ledger": ledger,
            "memory_mode": memory_mode if memory_mode is not None else current["memory_mode"],
        }
    )
    try:
        yield
    finally:
        _set_context(current)


class ContextPool(ThreadPoolExecutor):
    """A thread pool whose tasks run in a copy of the submitting thread's context."""

    def submit(self, fn: Callable, /, *args: Any, **kwargs: Any):  # type: ignore[override]
        ctx = contextvars.copy_context()
        return super().submit(ctx.run, functools.partial(fn, *args, **kwargs))

    def map(self, fn: Callable, *iterables: Any, timeout: Optional[float] = None, chunksize: int = 1):  # type: ignore[override]
        contexts = (contextvars.copy_context() for _ in iter(int, 1))

        def run(ctx: contextvars.Context, *args: Any) -> Any:
            return ctx.run(fn, *args)

        return super().map(run, contexts, *iterables, timeout=timeout, chunksize=chunksize)


# --------------------------------------------------------------------- errors
def format_error(error: BaseException, *, style: str = "repr") -> str:
    """Error text: ``repr(exc)`` (or ``Type: msg``) + blank line + traceback without langtrail frames."""
    frames = [f for f in traceback.extract_tb(error.__traceback__) if not f.filename.startswith(_PACKAGE_DIR)]
    lines = ["Traceback (most recent call last):\n", *traceback.format_list(frames)]
    lines += traceback.format_exception_only(type(error), error)
    head = repr(error) if style == "repr" else f"{type(error).__name__}: {error}"
    return head + "\n\n" + "".join(lines)


# --------------------------------------------------------------------- inputs
def _get_function_name(func: Callable) -> str:
    if isinstance(func, functools.partial):
        return _get_function_name(func.func)
    name = getattr(func, "__name__", None)
    if name:
        return name
    return type(func).__name__


def _signature(func: Callable) -> Optional[inspect.Signature]:
    for kwargs in ({"eval_str": True}, {}):
        try:
            return inspect.signature(func, **kwargs)
        except (NameError, TypeError, ValueError):
            continue
    return None


def _is_attachment_annotation(annotation: Any) -> bool:
    if annotation is Attachment:
        return True
    if isinstance(annotation, str):
        return annotation.split(".")[-1] == "Attachment"
    if typing.get_origin(annotation) is typing.Annotated:
        return any(a is Attachment for a in typing.get_args(annotation))
    return False


def _capture_inputs(sig: Optional[inspect.Signature], args: tuple, kwargs: dict) -> tuple[dict, dict]:
    """Bind arguments to the signature; return ``(inputs, attachments)``."""
    if sig is None:
        return {"args": args, "kwargs": kwargs}, {}
    try:
        bound = sig.bind_partial(*args, **kwargs)
        bound.apply_defaults()
    except TypeError as exc:
        logger.debug("langtrail: could not bind arguments: %s", exc)
        return {"args": args, "kwargs": kwargs}, {}
    inputs = dict(bound.arguments)
    attachments: dict = {}
    for name, param in sig.parameters.items():
        if name not in inputs:
            continue
        if name in ("self", "cls", "run_node"):
            inputs.pop(name)
        elif param.kind is inspect.Parameter.VAR_KEYWORD:
            inputs.update(inputs.pop(name) or {})
        elif _is_attachment_annotation(param.annotation):
            value = inputs.pop(name)
            if value is not None:
                attachments[name] = value
    return inputs, attachments


# ------------------------------------------------------------------ container
@dataclasses.dataclass
class _RunContainer:
    new_run: Optional[RunNode]
    context: contextvars.Context
    write: bool = False
    on_end: Optional[Callable[[RunNode], Any]] = None
    transform_outputs: Optional[Callable[[Any], Any]] = None
    ended: bool = False


def _normalize_outputs(value: Any) -> dict:
    if isinstance(value, dict):
        return value
    dump = getattr(value, "model_dump", None)
    if callable(dump) and not isinstance(value, type):
        try:
            dumped = dump(exclude_none=True, mode="json")
            if isinstance(dumped, dict):
                return dumped
        except Exception:
            pass
    return {"output": value}


def _setup_run(
    *,
    name: str,
    kind: str = "chain",
    inputs: Optional[dict] = None,
    attachments: Optional[dict] = None,
    options: Optional[dict] = None,
    metadata: Optional[dict] = None,
    tags: Optional[Sequence[str]] = None,
    ledger: Any = None,
    project: Optional[str] = None,
    transform_inputs: Optional[Callable[[dict], dict]] = None,
    invocation_params_fn: Optional[Callable[[dict], Optional[dict]]] = None,
    transform_outputs: Optional[Callable[[Any], Any]] = None,
    allow_file_attachments: bool = False,
    extra: Optional[dict] = None,
    method: str = "record",
) -> _RunContainer:
    """Create (and write) the start record of a run; return its container.

    Failures in capture code are logged and never raised to the caller.
    """
    cfg = dict(options or {})
    inputs = dict(inputs or {})
    ctx_values = current_context()
    ledger = cfg.get("ledger") or ledger or ctx_values["ledger"]
    if "parent" in cfg and cfg["parent"] is not None:
        try:
            parent = _resolve_parent(cfg["parent"])
        except Exception as exc:
            logger.warning("langtrail: ignoring invalid parent: %s", exc)
            parent = ctx_values["parent"]
        explicit_parent = parent is not None
    elif cfg.get("run_node") is not None:
        parent, explicit_parent = cfg["run_node"], True
    else:
        parent, explicit_parent = _deepest_parent(ctx_values["parent"]), False

    selected_project = (
        ctx_values["project"]
        or (parent.project if parent is not None else None)
        or cfg.get("project")
        or project
        or config.default_project()
    )
    if ctx_values["enabled"] is not None:
        enabled = ctx_values["enabled"]
    elif parent is not None or explicit_parent:
        enabled = True
    else:
        enabled = config.tracing_env_enabled()

    context = contextvars.copy_context()
    if not enabled and parent is None:
        return _RunContainer(new_run=None, context=context, on_end=cfg.get("on_end"))

    if kind not in KINDS:
        warnings.warn(f"Unrecognized kind: {kind!r}. Expected one of {KINDS}.", stacklevel=4)

    run_metadata = {**(cfg.get("metadata") or {}), **(ctx_values["metadata"] or {})}
    run_metadata.update(metadata or {})
    run_metadata["method"] = method
    run_tags = list(cfg.get("tags") or []) + list(ctx_values["tags"] or [])
    run_tags += list(tags or [])
    child_metadata = dict(run_metadata)
    child_tags = list(run_tags)

    notes: dict = {}
    if invocation_params_fn is not None:
        try:
            params = invocation_params_fn(inputs) or {}
            run_metadata.update({k: v for k, v in params.items() if v is not None})
        except Exception as exc:
            logger.debug("langtrail: invocation params function failed: %s", exc)
    if transform_inputs is not None:
        try:
            inputs = transform_inputs(inputs)
        except Exception as exc:
            logger.warning("langtrail: transform_inputs failed; storing raw inputs: %r", exc)
            notes["langtrail_transform_inputs_error"] = repr(exc)
    run_metadata.update(notes)

    run_extra = dict(extra or {})
    run_extra.update(cfg.get("run_extra") or {})
    run_extra["metadata"] = {**(run_extra.get("metadata") or {}), **run_metadata}
    run_id = cfg.get("run_id")
    run_name = cfg.get("name") or name
    try:
        if parent is not None:
            new_run = parent.child(
                name=run_name,
                kind=kind,
                run_id=run_id,
                spec={"name": run_name},
                inputs=inputs,
                tags=run_tags,
                extra=run_extra,
                attachments=attachments or {},
            )
            if ledger is not None:
                new_run.ledger = ledger
        else:
            new_run = RunNode(
                name=run_name,
                kind=kind,
                id=run_id,
                spec={"name": run_name},
                inputs=inputs,
                tags=run_tags,
                extra=run_extra,
                attachments=attachments or {},
                example_id=cfg.get("example_id"),
                project=selected_project,
                ledger=ledger,
                allow_file_attachments=allow_file_attachments,
            )
    except Exception as exc:
        logger.warning("langtrail: could not create run %r: %r", run_name, exc)
        return _RunContainer(new_run=None, context=context, on_end=cfg.get("on_end"))

    write = enabled is True
    if write:
        try:
            new_run.start_record()
        except Exception as exc:
            logger.warning("langtrail: failed to record start of run %r: %r", run_name, exc)

    def _enter() -> None:
        _PROJECT.set(selected_project)
        _PARENT_RUN.set(new_run)
        _METADATA.set(child_metadata)
        _TAGS.set(child_tags)

    context.run(_enter)
    return _RunContainer(
        new_run=new_run,
        context=context,
        write=write,
        on_end=cfg.get("on_end"),
        transform_outputs=transform_outputs,
    )


def _is_usage(value: Any) -> bool:
    """A token-usage dict (``input_tokens``, ``output_tokens``, ...), not a provider's raw ``usage``."""
    return isinstance(value, dict) and bool(value) and set(value) <= USAGE_KEYS


def _container_end(container: _RunContainer, outputs: Any = _NO_OUTPUT, error: Any = None) -> None:
    """End the run exactly once: shape outputs, record error and usage, write the update."""
    if container.ended:
        return
    container.ended = True
    run = container.new_run
    if run is None:
        return
    try:
        shaped: Optional[dict] = None
        if outputs is not _NO_OUTPUT:
            value = outputs
            if container.transform_outputs is not None:
                try:
                    value = container.transform_outputs(outputs)
                except Exception as exc:
                    logger.warning("langtrail: transform_outputs failed; storing raw output: %r", exc)
                    run.metadata["langtrail_transform_outputs_error"] = repr(exc)
                    value = outputs
            shaped = _normalize_outputs(value)
        error_text = None
        if error is not None:
            error_text = format_error(error) if isinstance(error, BaseException) else str(error)
        usage = None
        if isinstance(shaped, dict) and _is_usage(shaped.get("usage")):
            usage = shaped["usage"]
        if usage is None:
            usage = run.metadata.get("usage")
        if usage is not None:
            run.metadata["usage"] = usage
        run.end(outputs=shaped, error=error_text)
    except Exception as exc:  # never leave a run open because shaping failed
        logger.warning("langtrail: error while ending run %r: %r", run.name, exc)
        if run.end_time is None:
            run.end(error=str(error) if error is not None else None)
    if container.write:
        try:
            run.finish_record()
        except Exception as exc:
            logger.warning("langtrail: failed to record end of run %r: %r", run.name, exc)
    if container.on_end is not None:
        try:
            container.on_end(run)
        except Exception as exc:
            logger.warning("langtrail: on_end callback failed: %r", exc)


# -------------------------------------------------------------------- streams
class _StreamRecorder:
    """Collects chunks for a stream-like run and ends the run once."""

    def __init__(
        self,
        container: _RunContainer,
        kind: str,
        combine_stream: Optional[Callable[[list], Any]],
        transform_chunk: Optional[Callable[[Any], Any]],
    ) -> None:
        self.container = container
        self.kind = kind
        self.combine_stream = combine_stream
        self.transform_chunk = transform_chunk
        self.results: list = []

    def on_item(self, item: Any) -> None:
        value = item
        if self.transform_chunk is not None:
            try:
                value = self.transform_chunk(item)
            except Exception as exc:
                logger.debug("langtrail: transform_chunk failed: %r", exc)
        self.results.append(value)
        run = self.container.new_run
        if self.kind == "llm" and run is not None:
            run.add_event({"name": "new_token", "time": utc_now().isoformat(), "kwargs": {"token": value}})

    def reduced(self) -> Any:
        return _reduce_results(self.results, self.combine_stream)

    def finish(self, error: Optional[BaseException] = None) -> None:
        _container_end(self.container, outputs=self.reduced(), error=error)


def _reduce_results(results: list, combine_stream: Optional[Callable[[list], Any]]) -> Any:
    if not results:
        return None
    if combine_stream is None:
        return results
    try:
        return combine_stream(results)
    except Exception as exc:
        logger.warning("langtrail: combine_stream failed; storing the raw chunks: %r", exc)
        return results


class RecordedStream:
    """Proxy over a sync iterable that reports each item and ends the run once.

    The run ends when the stream is exhausted, raises, is closed, leaves a
    ``with`` block, or is garbage collected.
    """

    def __init__(
        self,
        stream: Any,
        on_item: Callable[[Any], None],
        on_finish: Callable[[Optional[BaseException]], None],
    ) -> None:
        self._rl_stream = stream
        self._rl_iter: Optional[Iterator] = None
        self._rl_on_item = on_item
        self._rl_on_finish = on_finish
        self._rl_done = False

    def _rl_finish(self, error: Optional[BaseException] = None) -> None:
        if self._rl_done:
            return
        self._rl_done = True
        try:
            self._rl_on_finish(error)
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("langtrail: failed to finish stream run: %r", exc)

    def __iter__(self) -> "RecordedStream":
        return self

    def __next__(self) -> Any:
        if self._rl_iter is None:
            self._rl_iter = iter(self._rl_stream)
        try:
            item = next(self._rl_iter)
        except StopIteration:
            self._rl_finish(None)
            raise
        except BaseException as exc:
            self._rl_finish(exc)
            raise
        try:
            self._rl_on_item(item)
        except Exception as exc:  # pragma: no cover - defensive
            logger.debug("langtrail: on_item failed: %r", exc)
        return item

    def close(self) -> Any:
        try:
            closer = getattr(self._rl_stream, "close", None)
            return closer() if callable(closer) else None
        finally:
            self._rl_finish(None)

    def __enter__(self) -> "RecordedStream":
        enter = getattr(self._rl_stream, "__enter__", None)
        if callable(enter):
            enter()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> Any:
        try:
            exit_ = getattr(self._rl_stream, "__exit__", None)
            return exit_(exc_type, exc, tb) if callable(exit_) else None
        finally:
            self._rl_finish(exc)

    def __del__(self) -> None:
        try:
            self._rl_finish(None)
        except Exception:
            pass

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_rl_"):
            raise AttributeError(name)
        return getattr(self._rl_stream, name)


class RecordedAsyncStream:
    """Async counterpart of :class:`RecordedStream`. An error raised while iterating is recorded on the run."""

    def __init__(
        self,
        stream: Any,
        on_item: Callable[[Any], None],
        on_finish: Callable[[Optional[BaseException]], None],
    ) -> None:
        self._rl_stream = stream
        self._rl_iter: Any = None
        self._rl_on_item = on_item
        self._rl_on_finish = on_finish
        self._rl_done = False

    def _rl_finish(self, error: Optional[BaseException] = None) -> None:
        if self._rl_done:
            return
        self._rl_done = True
        try:
            self._rl_on_finish(error)
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("langtrail: failed to finish stream run: %r", exc)

    def __aiter__(self) -> "RecordedAsyncStream":
        return self

    async def __anext__(self) -> Any:
        if self._rl_iter is None:
            self._rl_iter = self._rl_stream.__aiter__()
        try:
            item = await self._rl_iter.__anext__()
        except StopAsyncIteration:
            self._rl_finish(None)
            raise
        except BaseException as exc:
            self._rl_finish(exc)
            raise
        try:
            self._rl_on_item(item)
        except Exception as exc:  # pragma: no cover - defensive
            logger.debug("langtrail: on_item failed: %r", exc)
        return item

    async def aclose(self) -> None:
        try:
            closer = getattr(self._rl_stream, "aclose", None) or getattr(self._rl_stream, "close", None)
            if callable(closer):
                result = closer()
                if inspect.isawaitable(result):
                    await result
        finally:
            self._rl_finish(None)

    async def close(self) -> None:
        await self.aclose()

    async def __aenter__(self) -> "RecordedAsyncStream":
        enter = getattr(self._rl_stream, "__aenter__", None)
        if callable(enter):
            await enter()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> Any:
        try:
            exit_ = getattr(self._rl_stream, "__aexit__", None)
            return (await exit_(exc_type, exc, tb)) if callable(exit_) else None
        finally:
            self._rl_finish(exc)

    def __del__(self) -> None:
        try:
            self._rl_finish(None)
        except Exception:
            pass

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_rl_"):
            raise AttributeError(name)
        return getattr(self._rl_stream, name)


def _is_stream_result(value: Any) -> bool:
    if isinstance(value, (str, bytes, bytearray, Mapping, collections.abc.Sequence, collections.abc.Set)):
        return False
    if hasattr(value, "model_dump") or hasattr(value, "__dataclass_fields__"):
        return False  # pydantic models iterate over their fields; they are not streams
    return hasattr(value, "__iter__") or hasattr(value, "__aiter__")


# ------------------------------------------------------------------ record
def is_recorded_function(func: Any) -> bool:
    if getattr(func, "__langtrail_record__", False):
        return True
    if isinstance(func, functools.partial):
        return is_recorded_function(func.func)
    call = getattr(func, "__call__", None)
    return call is not None and call is not func and getattr(call, "__langtrail_record__", False)


def ensure_recorded(func: Callable, **kwargs: Any) -> Callable:
    return func if is_recorded_function(func) else record(**kwargs)(func)


def _is_async(func: Any) -> bool:
    return inspect.iscoroutinefunction(func) or inspect.iscoroutinefunction(getattr(func, "__wrapped__", None))


async def _await_in(awaitable: Any) -> Any:
    return await awaitable


_RECORD_OPTIONS = {
    "name",
    "metadata",
    "tags",
    "ledger",
    "combine_stream",
    "project",
    "transform_inputs",
    "transform_outputs",
    "transform_chunk",
    "_invocation_params_fn",
    "allow_file_attachments",
    "extra",
}


def record(*args: Any, **kwargs: Any) -> Any:
    """Record each call of a function as a run. Use bare (``@record``) or with options.

    Options: ``kind`` (positional or keyword), ``name``, ``metadata``,
    ``tags``, ``ledger``, ``combine_stream``, ``project``, ``transform_inputs``,
    ``transform_outputs``, ``transform_chunk``, ``allow_file_attachments``.
    Per call, pass ``langtrail_extra={...}`` with
    ``name, example_id, run_extra, parent, run_node, project,
    metadata, tags, run_id, ledger, on_end``.
    """
    if len(args) == 1 and callable(args[0]) and not kwargs and not isinstance(args[0], str):
        return _make_record(args[0], kind="chain", options={})
    kind = args[0] if args else kwargs.pop("kind", "chain")
    unknown = set(kwargs) - _RECORD_OPTIONS
    if unknown:
        warnings.warn(f"record ignores unknown arguments: {sorted(unknown)}", DeprecationWarning, stacklevel=2)
    if kwargs.get("extra") is not None:
        warnings.warn("record(extra=...) is deprecated; use metadata", DeprecationWarning, stacklevel=2)
    options = {k: v for k, v in kwargs.items() if k in _RECORD_OPTIONS}

    def decorator(func: Callable) -> Callable:
        return _make_record(func, kind=kind, options=options)

    return decorator


def _make_record(func: Callable, *, kind: str, options: dict) -> Callable:
    sig = _signature(func)
    accepts_run_node = sig is not None and "run_node" in sig.parameters
    name = options.get("name") or _get_function_name(func)
    combine_stream = options.get("combine_stream")
    transform_chunk = options.get("transform_chunk")

    def setup(args: tuple, kwargs: dict) -> _RunContainer:
        cfg: dict = {}
        for key in _EXTRA_KWARGS:
            value = kwargs.pop(key, None)
            if value:
                cfg.update(value)
        try:
            inputs, attachments = _capture_inputs(sig, args, kwargs)
        except Exception as exc:  # pragma: no cover - defensive
            logger.debug("langtrail: input capture failed: %r", exc)
            inputs, attachments = {"args": args, "kwargs": kwargs}, {}
        container = _setup_run(
            name=name,
            kind=kind,
            inputs=inputs,
            attachments=attachments,
            options=cfg,
            metadata=options.get("metadata"),
            tags=options.get("tags"),
            ledger=options.get("ledger"),
            project=options.get("project"),
            transform_inputs=options.get("transform_inputs"),
            invocation_params_fn=options.get("_invocation_params_fn"),
            transform_outputs=options.get("transform_outputs"),
            allow_file_attachments=options.get("allow_file_attachments", False),
            extra=options.get("extra"),
        )
        if accepts_run_node and "run_node" not in kwargs:
            kwargs["run_node"] = container.new_run
        return container

    def recorder(container: _RunContainer) -> _StreamRecorder:
        return _StreamRecorder(container, kind, combine_stream, transform_chunk)

    def wrap_result_stream(container: _RunContainer, result: Any) -> Any:
        if not _is_stream_result(result):
            _container_end(container, outputs=result)
            return result
        rec = recorder(container)
        if hasattr(result, "__aiter__"):
            return RecordedAsyncStream(result, rec.on_item, rec.finish)
        return RecordedStream(result, rec.on_item, rec.finish)

    if inspect.isasyncgenfunction(func):

        @functools.wraps(func)
        async def async_generator_wrapper(*args: Any, **kwargs: Any) -> Any:
            container = setup(args, kwargs)
            rec = recorder(container)
            ctx = container.context
            try:
                agen = ctx.run(func, *args, **kwargs)
                if inspect.iscoroutine(agen):
                    agen = await asyncio.create_task(agen, context=ctx)
            except BaseException as exc:
                _container_end(container, error=exc)
                raise
            send_value: Any = None
            throw_value: Optional[BaseException] = None
            while True:
                try:
                    if throw_value is not None:
                        exc_in, throw_value = throw_value, None
                        step = _await_in(agen.athrow(exc_in))
                    else:
                        step = _await_in(agen.asend(send_value))
                    item = await asyncio.create_task(step, context=ctx)
                except StopAsyncIteration:
                    rec.finish(None)
                    return
                except BaseException as exc:
                    rec.finish(exc)
                    raise
                rec.on_item(item)
                try:
                    send_value = yield item
                except GeneratorExit:
                    try:
                        await agen.aclose()
                    finally:
                        rec.finish(None)
                    raise
                except BaseException as exc:
                    throw_value = exc

        wrapper: Callable = async_generator_wrapper

    elif inspect.isgeneratorfunction(func):

        @functools.wraps(func)
        def generator_wrapper(*args: Any, **kwargs: Any) -> Any:
            container = setup(args, kwargs)
            rec = recorder(container)
            ctx = container.context
            try:
                gen = ctx.run(func, *args, **kwargs)
            except BaseException as exc:
                _container_end(container, error=exc)
                raise
            send_value: Any = None
            throw_value: Optional[BaseException] = None
            while True:
                try:
                    if throw_value is not None:
                        exc_in, throw_value = throw_value, None
                        item = ctx.run(gen.throw, exc_in)
                    else:
                        item = ctx.run(gen.send, send_value)
                except StopIteration as stop:
                    if stop.value is not None:
                        rec.results.append(stop.value)
                    rec.finish(None)
                    return stop.value
                except BaseException as exc:
                    rec.finish(exc)
                    raise
                rec.on_item(item)
                try:
                    send_value = yield item
                except GeneratorExit:
                    try:
                        gen.close()
                    finally:
                        rec.finish(None)
                    raise
                except BaseException as exc:
                    throw_value = exc

        wrapper = generator_wrapper

    elif _is_async(func):

        @functools.wraps(func)
        async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
            container = setup(args, kwargs)
            ctx = container.context
            try:
                awaitable = ctx.run(func, *args, **kwargs)
                if not inspect.iscoroutine(awaitable):
                    awaitable = _await_in(awaitable)
                result = await asyncio.create_task(awaitable, context=ctx)
            except BaseException as exc:
                _container_end(container, error=exc)
                raise
            if combine_stream is not None:
                return wrap_result_stream(container, result)
            _container_end(container, outputs=result)
            return result

        wrapper = async_wrapper

    else:

        @functools.wraps(func)
        def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
            container = setup(args, kwargs)
            try:
                result = container.context.run(func, *args, **kwargs)
            except BaseException as exc:
                _container_end(container, error=exc)
                raise
            if combine_stream is not None:
                return wrap_result_stream(container, result)
            _container_end(container, outputs=result)
            return result

        wrapper = sync_wrapper

    wrapper.__langtrail_record__ = True  # type: ignore[attr-defined]
    return wrapper


# ------------------------------------------------------------------------ step
class step:
    """Context manager (sync and async) that records a block as a run.

    Outputs are not captured automatically; call ``run.end(outputs=...)``.
    """

    def __init__(
        self,
        name: str,
        kind: str = "chain",
        *,
        inputs: Optional[dict] = None,
        extra: Optional[dict] = None,
        project: Optional[str] = None,
        parent: Any = None,
        tags: Optional[list] = None,
        metadata: Optional[dict] = None,
        ledger: Any = None,
        run_id: Any = None,
        example_id: Any = None,
        exceptions_to_handle: Optional[tuple] = None,
        attachments: Optional[dict] = None,
        _end_on_exit: bool = True,
        **kwargs: Any,
    ) -> None:
        if kwargs:
            warnings.warn(f"step ignores unknown arguments: {sorted(kwargs)}", DeprecationWarning, stacklevel=2)
        self.name = name
        self.kind = kind
        self.inputs = inputs
        self.extra = extra
        self.project = project
        self.parent = parent
        self.tags = tags
        self.metadata = metadata
        self.ledger = ledger
        self.run_id = run_id
        self.example_id = example_id
        self.exceptions_to_handle = exceptions_to_handle
        self.attachments = attachments
        self._end_on_exit = _end_on_exit
        self.new_run: Optional[RunNode] = None
        self._saved: Optional[dict] = None
        self._enabled: Union[bool, str] = False

    def _setup(self) -> RunNode:
        self._saved = current_context()
        ctx = self._saved
        enabled = recording_enabled(ctx)
        self._enabled = enabled
        if self.parent == "ignore":
            parent_run = None
        elif self.parent is not None:
            parent_run = _resolve_parent(self.parent)
        else:
            parent_run = _deepest_parent(ctx["parent"])
        project = (
            self.project
            or ctx["project"]
            or (parent_run.project if parent_run is not None else None)
            or config.default_project()
        )
        tags = sorted(set(self.tags or []) | set(ctx["tags"] or []))
        metadata = {**(self.metadata or {}), **(ctx["metadata"] or {}), "method": "step"}
        extra = dict(self.extra or {})
        extra["metadata"] = {**(extra.get("metadata") or {}), **metadata}
        ledger = self.ledger or ctx["ledger"]
        if parent_run is not None and enabled:
            run = parent_run.child(
                name=self.name,
                kind=self.kind,
                run_id=self.run_id,
                inputs=self.inputs,
                tags=tags,
                extra=extra,
                attachments=self.attachments,
            )
            if ledger is not None:
                run.ledger = ledger
        else:
            run = RunNode(
                name=self.name,
                id=self.run_id,
                example_id=self.example_id,
                kind=self.kind,
                extra=extra,
                project=project,
                inputs=self.inputs or {},
                tags=tags,
                ledger=ledger,
                attachments=self.attachments or {},
            )
        if enabled is True:
            try:
                run.start_record()
            except Exception as exc:
                logger.warning("langtrail: failed to record start of %r: %r", self.name, exc)
        if enabled:
            _TAGS.set(tags)
            _METADATA.set(metadata)
            _PARENT_RUN.set(run)
            _PROJECT.set(project)
            _LEDGER.set(ledger)
        self.new_run = run
        return run

    def _teardown(self, exc_type: Any, exc: Optional[BaseException], tb: Any) -> None:
        run = self.new_run
        try:
            if run is not None:
                if exc is not None and not (self.exceptions_to_handle and isinstance(exc, self.exceptions_to_handle)):
                    run.end(error=format_error(exc, style="type"))
                if self._enabled is True and self._end_on_exit:
                    try:
                        run.finish_record()
                    except Exception as err:
                        logger.warning("langtrail: failed to record end of %r: %r", self.name, err)
        finally:
            if self._saved is not None:
                _set_context(self._saved)

    def __enter__(self) -> RunNode:
        return self._setup()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._teardown(exc_type, exc, tb)

    async def __aenter__(self) -> RunNode:
        return self._setup()

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._teardown(exc_type, exc, tb)


def new_run_id() -> uuid.UUID:
    return uuid.uuid4()

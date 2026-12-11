# Copyright 2026 Chris Lindeman
# SPDX-License-Identifier: Apache-2.0

"""Configuration from ``LANGTRAIL_*`` environment variables.

Values are read on every call (not memoised), so changing ``os.environ`` takes
effect immediately. The only environment variable langtrail sets is
LITELLM_LOCAL_MODEL_COST_MAP, at import, and only when it is unset.
"""

from __future__ import annotations

import os
from pathlib import Path

_FALSE = {"false", "0", "off", "no"}
_TRUE = {"true", "1", "on", "yes"}

DEFAULT_PROJECT = "default"


def get_env(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(f"LANGTRAIL_{name}")
    if value is None:
        return default
    return value.strip()


def env_flag(name: str, default: bool) -> bool:
    value = get_env(name)
    if value is None or value == "":
        return default
    lowered = value.lower()
    if lowered in _TRUE:
        return True
    if lowered in _FALSE:
        return False
    return default


def tracing_env_enabled() -> bool:
    """``LANGTRAIL_TRACING``: on unless set to false/0/off/no."""
    return env_flag("TRACING", True)


def default_project() -> str:
    return get_env("PROJECT") or DEFAULT_PROJECT


def default_db_path() -> Path:
    value = get_env("DB")
    if value:
        return Path(value).expanduser()
    return Path.home() / ".langtrail" / "traces.db"


def sampling_rate() -> float | None:
    value = get_env("SAMPLING_RATE")
    if value is None or value == "":
        return None
    try:
        rate = float(value)
    except ValueError as exc:
        raise ValueError(f"LANGTRAIL_SAMPLING_RATE must be a number in [0, 1], got {value!r}") from exc
    if not 0 <= rate <= 1:
        raise ValueError(f"LANGTRAIL_SAMPLING_RATE must be in [0, 1], got {rate}")
    return rate


MEMORY_MODES = ("tree", "bounded")


def memory_mode_env() -> str:
    """``LANGTRAIL_MEMORY_MODE``: ``tree`` (default) or ``bounded``.

    An unrecognized value falls back to ``tree`` with a warning, so a typo
    never turns recording off.
    """
    value = (get_env("MEMORY_MODE") or "").lower()
    if not value:
        return "tree"
    if value in MEMORY_MODES:
        return value
    import warnings

    warnings.warn(
        f"LANGTRAIL_MEMORY_MODE must be one of {MEMORY_MODES}, got {value!r}; using 'tree'",
        RuntimeWarning,
        stacklevel=2,
    )
    return "tree"


def hide_inputs_env() -> bool:
    return env_flag("HIDE_INPUTS", False)


def hide_outputs_env() -> bool:
    return env_flag("HIDE_OUTPUTS", False)


def hide_metadata_env() -> bool:
    return env_flag("HIDE_METADATA", False)

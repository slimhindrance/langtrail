# Copyright 2026 Chris Lindeman
# SPDX-License-Identifier: Apache-2.0

"""Configuration from ``LINDEMAN_TRACE_*`` environment variables.

Values are read on every call (not memoised), so changing ``os.environ`` takes
effect immediately. The only environment variable lindeman-trace sets is
LITELLM_LOCAL_MODEL_COST_MAP, at import, and only when it is unset.
"""

from __future__ import annotations

import os
from pathlib import Path

_FALSE = {"false", "0", "off", "no"}
_TRUE = {"true", "1", "on", "yes"}

DEFAULT_PROJECT = "default"


def get_env(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(f"LINDEMAN_TRACE_{name}")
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
    """``LINDEMAN_TRACE_TRACING``: on unless set to false/0/off/no."""
    return env_flag("TRACING", True)


def default_project() -> str:
    return get_env("PROJECT") or DEFAULT_PROJECT


def default_db_path() -> Path:
    value = get_env("DB")
    if value:
        return Path(value).expanduser()
    return Path.home() / ".lindeman-trace" / "traces.db"


def sampling_rate() -> float | None:
    value = get_env("SAMPLING_RATE")
    if value is None or value == "":
        return None
    try:
        rate = float(value)
    except ValueError as exc:
        raise ValueError(f"LINDEMAN_TRACE_SAMPLING_RATE must be a number in [0, 1], got {value!r}") from exc
    if not 0 <= rate <= 1:
        raise ValueError(f"LINDEMAN_TRACE_SAMPLING_RATE must be in [0, 1], got {rate}")
    return rate


def hide_inputs_env() -> bool:
    return env_flag("HIDE_INPUTS", False)


def hide_outputs_env() -> bool:
    return env_flag("HIDE_OUTPUTS", False)


def hide_metadata_env() -> bool:
    return env_flag("HIDE_METADATA", False)

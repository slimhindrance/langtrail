# Copyright 2026 Chris Lindeman
# SPDX-License-Identifier: Apache-2.0

"""langtrail: local-only tracing, assessment and a record viewer.

Records function and model calls to a SQLite file on this machine and never
makes network calls.
"""

import os as _os

# LiteLLM downloads its model price list from the internet when it is
# imported. langtrail records no cost, so point LiteLLM at the copy bundled
# with the package instead. Only takes effect if langtrail is imported before
# litellm; a value the user already set is left alone.
_os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

from langtrail._version import __author__, __version__
from langtrail.assessment.scorer import Score, Scores
from langtrail.capture import (
    ContextPool,
    current_context,
    current_run,
    ledger_context,
    record,
    step,
)
from langtrail.ledger import Ledger, default_ledger
from langtrail.run_node import RunNode
from langtrail.schemas import Attachment
from langtrail import assessment, wrappers  # noqa: E402  (submodules as attributes)

__all__ = [
    "Attachment",
    "ContextPool",
    "Ledger",
    "RunNode",
    "Score",
    "Scores",
    "__author__",
    "__version__",
    "current_context",
    "current_run",
    "default_ledger",
    "ledger_context",
    "record",
    "step",
]

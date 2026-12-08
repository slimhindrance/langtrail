# Copyright 2026 Chris Lindeman
# SPDX-License-Identifier: Apache-2.0

import os

import pytest

import lindeman_trace
from lindeman_trace import ledger as ledger_module


@pytest.fixture(autouse=True)
def isolated_db(tmp_path, monkeypatch):
    """Every test gets its own database file and a clean environment (no LINDEMAN_TRACE_* and no LangChain tracing variables)."""
    for name in list(os.environ):
        if name.startswith(("LINDEMAN_TRACE_", "LANGSMITH_", "LANGCHAIN_")):
            monkeypatch.delenv(name, raising=False)
    db = tmp_path / "ledger.db"
    monkeypatch.setenv("LINDEMAN_TRACE_DB", str(db))
    yield db
    for c in list(ledger_module._DEFAULT_LEDGERS.values()):
        c.flush()


@pytest.fixture
def ledger(isolated_db):
    return lindeman_trace.default_ledger()

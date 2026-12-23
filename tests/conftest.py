# Copyright 2026 Chris Lindeman
# SPDX-License-Identifier: Apache-2.0

import os

import pytest

import langtrail
from langtrail import ledger as ledger_module


@pytest.fixture(autouse=True)
def isolated_db(tmp_path, monkeypatch):
    """Every test gets its own database file and a clean environment (no LANGTRAIL_* and no LangChain tracing variables)."""
    for name in list(os.environ):
        if name.startswith(("LANGTRAIL_", "LANGSMITH_", "LANGCHAIN_")):
            monkeypatch.delenv(name, raising=False)
    db = tmp_path / "ledger.db"
    monkeypatch.setenv("LANGTRAIL_DB", str(db))
    yield db
    for c in list(ledger_module._DEFAULT_LEDGERS.values()):
        c.flush()


@pytest.fixture
def ledger(isolated_db):
    return langtrail.default_ledger()


@pytest.fixture(scope="session")
def pki(tmp_path_factory):
    """Throwaway certificates for the TLS tests (see ``tests/collector_helpers.py``)."""
    from tests.collector_helpers import make_certificates

    certificates = make_certificates(tmp_path_factory.mktemp("pki"))
    if certificates is None:
        pytest.skip("the openssl command is needed to make test certificates")
    return certificates

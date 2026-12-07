# Copyright 2026 Chris Lindeman
# SPDX-License-Identifier: Apache-2.0

"""Shared test helpers."""


def all_runs(ledger, **kwargs):
    ledger.flush()
    return list(ledger.list_runs(**kwargs))


def by_name(ledger, name):
    runs = all_runs(ledger, name=name)
    assert runs, f"no run named {name}"
    return runs[0]

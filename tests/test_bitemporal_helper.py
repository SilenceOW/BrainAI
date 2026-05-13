"""Unit tests for bitemporal_clause SQL helper. No DB required."""

from datetime import datetime

import pytest

from brainai_core.services._bitemporal import bitemporal_clause


def test_default_returns_current_active_clause():
    sql, params, idx = bitemporal_clause(
        as_of=None, include_invalidated=False, start_param=3,
    )
    assert sql.startswith("AND ")
    assert "invalid_at IS NULL OR invalid_at > NOW()" in sql
    assert params == []
    assert idx == 3  # no positional params consumed


def test_include_invalidated_returns_empty():
    sql, params, idx = bitemporal_clause(
        as_of=None, include_invalidated=True, start_param=3,
    )
    assert sql == ""
    assert params == []
    assert idx == 3


def test_as_of_uses_positional_param():
    t = datetime(2026, 5, 1)
    sql, params, idx = bitemporal_clause(
        as_of=t, include_invalidated=False, start_param=5,
    )
    assert "$5" in sql
    assert "valid_at IS NULL OR valid_at <= $5" in sql
    assert "invalid_at IS NULL OR invalid_at > $5" in sql
    assert params == [t]
    assert idx == 6


def test_as_of_with_include_invalidated_returns_empty():
    """V1 semantics: include_invalidated=True wins, as_of ignored.
    'Audit at time T' as separate use case → defer to v2."""
    sql, params, idx = bitemporal_clause(
        as_of=datetime(2026, 5, 1), include_invalidated=True, start_param=3,
    )
    assert sql == ""
    assert params == []
    assert idx == 3


def test_column_prefix_for_joins():
    sql, params, idx = bitemporal_clause(
        as_of=None, include_invalidated=False, start_param=3,
        column_prefix="m.",
    )
    assert "m.invalid_at IS NULL OR m.invalid_at > NOW()" in sql
    # No naked column reference
    rest = sql.replace("m.invalid_at", "")
    assert "invalid_at" not in rest

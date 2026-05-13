"""SQL helper for bitemporal filtering across all retrieval paths.

Single source of truth for the (as_of, include_invalidated) semantics
defined in docs/superpowers/specs/2026-05-13-bitemporal-recall-design.md.

Semantics matrix:
    (None,         False) → "AND (invalid_at IS NULL OR invalid_at > NOW())"
    (None,         True ) → ""  (full history, no temporal filter)
    (datetime,     False) → "AND (valid_at IS NULL OR valid_at <= $N)
                              AND (invalid_at IS NULL OR invalid_at > $N)"
    (datetime,     True ) → ""  (v1: full history wins; audit-at-T deferred)
"""

from datetime import datetime


def bitemporal_clause(
    as_of: datetime | None,
    include_invalidated: bool,
    start_param: int,
    column_prefix: str = "",
) -> tuple[str, list, int]:
    """Build SQL fragment for bitemporal filtering.

    Args:
        as_of: Temporal lens. None = current time (uses NOW()).
        include_invalidated: If True, skip all bitemporal filtering (caller
            wants audit trail). If False, exclude invalidated facts at the
            temporal lens.
        start_param: Next available $N positional parameter index for asyncpg.
        column_prefix: Optional table alias prefix (e.g. "m." for JOINs).

    Returns:
        (sql_fragment, params_list, next_param_idx)
        sql_fragment starts with 'AND ' if non-empty; '' when
            include_invalidated is True.
        params_list is empty when as_of is None.
    """
    if include_invalidated:
        return ("", [], start_param)

    p = column_prefix
    if as_of is not None:
        clause = (
            f"AND ({p}valid_at IS NULL OR {p}valid_at <= ${start_param}) "
            f"AND ({p}invalid_at IS NULL OR {p}invalid_at > ${start_param})"
        )
        return (clause, [as_of], start_param + 1)

    clause = f"AND ({p}invalid_at IS NULL OR {p}invalid_at > NOW())"
    return (clause, [], start_param)

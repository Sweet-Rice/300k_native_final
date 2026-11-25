"""Level shares by step: the built-in Stage B curriculum and --curriculum tables."""
from __future__ import annotations

import math

from .common import LEVELS, STAGE_B_CURRICULUM


def shares_at(step: int) -> tuple[float, ...]:
    """L0..L4 shares of the Stage B curriculum at ``step``; steps past the table keep the last row."""
    if step < 0:
        raise ValueError(f"step {step} < 0")
    for first, end, shares in STAGE_B_CURRICULUM:
        if first <= step < end:
            return shares
    return STAGE_B_CURRICULUM[-1][2]


STAGE_B_STEPS = STAGE_B_CURRICULUM[-1][1]


def curriculum_shares(step: int, total: int = STAGE_B_STEPS) -> tuple[float, ...]:
    """Curriculum shares at 0-based ``step`` of a run of ``total`` steps: the table's step
    ranges stretched to ``total`` (step s reads row floor(s * 20000 / total)); at the default 20,000
    this is ``shares_at(step)``."""
    if total < 1:
        raise ValueError(f"total {total} < 1")
    return shares_at(step * STAGE_B_STEPS // total)


Curriculum = tuple[tuple[int, tuple[float, ...]], ...]


def parse_curriculum(text: str) -> Curriculum:
    """Parse "STEP:L0,L1,L2,L3,L4;STEP:..." into ((first step, shares), ...) with ABSOLUTE step
    boundaries: the first entry must be step 0, steps strictly increase, each entry's shares are
    {LEVELS} non-negative percentages normalised to sum 1. The last entry holds until the end.
    Raises ValueError on any malformed entry."""
    entries = [e.strip() for e in text.split(";") if e.strip()]
    if not entries:
        raise ValueError("empty curriculum")
    out: list[tuple[int, tuple[float, ...]]] = []
    for e in entries:
        head, sep, rest = e.partition(":")
        if not sep:
            raise ValueError(f"entry {e!r}: expected STEP:L0,L1,L2,L3,L4")
        try:
            first = int(head.strip())
            values = tuple(float(x) for x in rest.split(","))
        except ValueError:
            raise ValueError(f"entry {e!r}: expected an integer step and {LEVELS} numbers") from None
        if len(values) != LEVELS or min(values) < 0 or not sum(values) > 0 \
                or not all(math.isfinite(v) for v in values):
            raise ValueError(f"entry {e!r}: need {LEVELS} non-negative shares with a positive sum")
        if out and first <= out[-1][0]:
            raise ValueError(f"entry {e!r}: steps must strictly increase")
        total = sum(values)
        out.append((first, tuple(v / total for v in values)))
    if out[0][0] != 0:
        raise ValueError(f"the first entry must start at step 0, not {out[0][0]}")
    return tuple(out)


def table_shares(table: Curriculum, step: int) -> tuple[float, ...]:
    """Shares of 0-based ``step`` in a ``parse_curriculum`` table: the last entry whose first
    step is <= ``step``."""
    if step < 0:
        raise ValueError(f"step {step} < 0")
    found = table[0][1]
    for first, shares in table:
        if first > step:
            break
        found = shares
    return found

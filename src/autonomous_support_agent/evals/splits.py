"""Deterministic Retail task split definitions (Smoke / Dev / Held-Out).

Keeping split boundaries fixed guarantees every experiment in docs/experiments.md
is directly comparable without data leakage into the Held-Out set.
"""

from typing import Any, Literal

SplitName = Literal["smoke", "dev", "held_out"]

# Non-overlapping slices over the 114 Retail tasks:
# - smoke:    3 tasks  (fast sanity check)
# - dev:      15 tasks (iterative engineering & ablation)
# - held_out: 25 tasks (locked until milestone evaluations)
SPLIT_SLICES: dict[SplitName, slice] = {
    "smoke": slice(0, 3),
    "dev": slice(3, 18),
    "held_out": slice(18, 43),
}


def select_tasks(all_tasks: list[Any], split: SplitName) -> list[Any]:
    """Return the deterministic task subset for the requested split."""
    return all_tasks[SPLIT_SLICES[split]]

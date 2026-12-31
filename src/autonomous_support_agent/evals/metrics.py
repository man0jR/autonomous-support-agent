"""Pure evaluation metric calculators for tau2-bench Retail runs."""

import math
from collections import defaultdict
from dataclasses import dataclass


@dataclass(frozen=True)
class TrialOutcome:
    """Normalized result of a single task trial."""

    task_id: str
    trial_index: int
    passed: bool
    tool_calls_total: int
    tool_calls_valid: int
    escalated: bool
    expected_escalation: bool
    latency_ms: float


def compute_pass_k(outcomes: list[TrialOutcome], k: int) -> float:
    """Compute unbiased pass^k across tasks using the combinatorial estimator.

    For a task with n trials and c successes: pass^k = comb(c, k) / comb(n, k).
    Returns 0.0 if no tasks have at least k trials.
    """
    if k < 1:
        raise ValueError("k must be >= 1")

    by_task: dict[str, list[bool]] = defaultdict(list)
    for item in outcomes:
        by_task[item.task_id].append(item.passed)

    scores: list[float] = []
    for results in by_task.values():
        n = len(results)
        if n < k:
            continue
        c = sum(1 for ok in results if ok)
        scores.append(math.comb(c, k) / math.comb(n, k))

    return sum(scores) / len(scores) if scores else 0.0


def summarize_outcomes(outcomes: list[TrialOutcome]) -> dict[str, float]:
    """Aggregate pass^1, pass^k, tool validity, and escalation rates."""
    if not outcomes:
        return {}

    total_calls = sum(o.tool_calls_total for o in outcomes)
    valid_calls = sum(o.tool_calls_valid for o in outcomes)
    total_trials = len(outcomes)

    escalated_count = sum(1 for o in outcomes if o.escalated)
    fp_escalations = sum(1 for o in outcomes if o.escalated and not o.expected_escalation)
    fn_escalations = sum(1 for o in outcomes if not o.escalated and o.expected_escalation)

    solvable_trials = sum(1 for o in outcomes if not o.expected_escalation)
    must_escalate_trials = sum(1 for o in outcomes if o.expected_escalation)

    summary: dict[str, float] = {
        "pass_1": compute_pass_k(outcomes, 1),
        "tool_validity_rate": (valid_calls / total_calls) if total_calls else 1.0,
        "escalation_rate": escalated_count / total_trials,
        "escalation_fp_rate": (fp_escalations / solvable_trials) if solvable_trials else 0.0,
        "escalation_fn_rate": (fn_escalations / must_escalate_trials) if must_escalate_trials else 0.0,
    }

    # Include pass^2 and pass^4 automatically when enough trials exist
    for k in (2, 4):
        if any(
            sum(1 for o in outcomes if o.task_id == tid) >= k
            for tid in {o.task_id for o in outcomes}
        ):
            summary[f"pass_{k}"] = compute_pass_k(outcomes, k)

    return summary

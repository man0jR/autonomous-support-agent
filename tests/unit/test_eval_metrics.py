"""Unit tests for pass^k and escalation metric calculations."""

import pytest

from autonomous_support_agent.evals.metrics import (
    TrialOutcome,
    compute_pass_k,
    summarize_outcomes,
)


def _outcome(
    task_id: str,
    trial: int,
    passed: bool,
    *,
    escalated: bool = False,
    expected_escalation: bool = False,
) -> TrialOutcome:
    return TrialOutcome(
        task_id=task_id,
        trial_index=trial,
        passed=passed,
        tool_calls_total=4,
        tool_calls_valid=3,
        escalated=escalated,
        expected_escalation=expected_escalation,
        latency_ms=1200.0,
    )


def test_pass_k_combinatorial_math() -> None:
    # Task A: 4/4 passes -> pass^1=1.0, pass^2=1.0, pass^4=1.0
    # Task B: 2/4 passes -> pass^1=0.5, pass^2=comb(2,2)/comb(4,2)=1/6, pass^4=0.0
    outcomes = [
        _outcome("t1", 0, True),
        _outcome("t1", 1, True),
        _outcome("t1", 2, True),
        _outcome("t1", 3, True),
        _outcome("t2", 0, True),
        _outcome("t2", 1, True),
        _outcome("t2", 2, False),
        _outcome("t2", 3, False),
    ]

    assert compute_pass_k(outcomes, 1) == pytest.approx(0.75)
    assert compute_pass_k(outcomes, 2) == pytest.approx((1.0 + 1 / 6) / 2)
    assert compute_pass_k(outcomes, 4) == pytest.approx(0.5)


def test_summarize_outcomes_tracks_tool_validity_and_escalations() -> None:
    outcomes = [
        _outcome("t1", 0, True, escalated=False, expected_escalation=False),
        _outcome("t2", 0, False, escalated=True, expected_escalation=False),  # FP
        _outcome("t3", 0, True, escalated=True, expected_escalation=True),
        _outcome("t4", 0, False, escalated=False, expected_escalation=True),  # FN
    ]

    summary = summarize_outcomes(outcomes)

    assert summary["pass_1"] == pytest.approx(0.5)
    assert summary["tool_validity_rate"] == pytest.approx(0.75)
    assert summary["escalation_rate"] == pytest.approx(0.5)
    assert summary["escalation_fp_rate"] == pytest.approx(0.5)
    assert summary["escalation_fn_rate"] == pytest.approx(0.5)

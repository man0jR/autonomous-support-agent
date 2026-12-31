"""CLI entrypoint for `uv run support-eval`."""

import argparse

from autonomous_support_agent.config import AppSettings
from autonomous_support_agent.evals.runner import run_retail_eval


def main() -> None:
    parser = argparse.ArgumentParser(description="Run tau2-bench Retail evaluations.")
    parser.add_argument(
        "--split",
        choices=["smoke", "dev", "held_out"],
        default="smoke",
        help="Dataset split to evaluate (default: smoke).",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=1,
        help="Number of independent trials per task (use 4 for pass^4).",
    )
    parser.add_argument(
        "--user-model",
        default="gpt-4o-mini",
        help="Frozen user-simulator model for LiteLLM (default: gpt-4o-mini).",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=100,
        help="Maximum orchestrator hops per simulation (default: 100).",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=5,
        help="Concurrent trial workers (default: 5).",
    )

    args = parser.parse_args()

    settings = AppSettings()
    print(
        f"Running tau2-bench Retail | split={args.split} | trials={args.trials} | "
        f"agent={settings.llm_model} (reasoning={settings.llm_reasoning_effort}) | "
        f"user_sim={args.user_model}"
    )

    _, summary = run_retail_eval(
        settings=settings,
        split=args.split,
        trials=args.trials,
        user_llm=args.user_model,
    )

    print("\n--- Evaluation Summary ---")
    for metric, value in summary.items():
        print(f"  {metric:<22}: {value:.3f}")

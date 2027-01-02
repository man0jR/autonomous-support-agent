"""CLI entrypoint for `uv run support-eval`."""

import argparse
import logging
import sys

from loguru import logger as loguru_logger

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
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Print outer-loop and LangGraph step-by-step execution trace.",
    )
    parser.add_argument(
        "--tool-backend",
        choices=["direct", "mcp"],
        default="mcp",
        help="Tool execution backend: direct (Tau2EnvToolClient) or mcp (MCPToolClient).",
    )

    args = parser.parse_args()

    if args.verbose:
        loguru_logger.remove()
        loguru_logger.add(sys.stderr, level="WARNING")
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(message)s"))
        pkg_logger = logging.getLogger("autonomous_support_agent")
        pkg_logger.setLevel(logging.DEBUG)
        pkg_logger.addHandler(handler)
        pkg_logger.propagate = False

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
        max_workers=args.max_workers,
        max_steps=args.max_steps,
        tool_backend=args.tool_backend,
    )

    print("\n--- Evaluation Summary ---")
    for metric, value in summary.items():
        print(f"  {metric:<22}: {value:.3f}")

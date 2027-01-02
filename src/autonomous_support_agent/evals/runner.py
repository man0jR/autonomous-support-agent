"""Runs tau2-bench Retail evaluations against our agent and aggregates metrics."""

import asyncio
import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import AsyncExitStack
from typing import Any, Literal

from mcp import Client
from tau2.data_model.semantic_communication import CommunicateScoring
from tau2.domains.retail.environment import get_environment, get_tasks
from tau2.evaluator.evaluator import EvaluationType, evaluate_simulation
from tau2.orchestrator.orchestrator import Orchestrator
from tau2.user.user_simulator import UserSimulator

from autonomous_support_agent.adapters.llm import OpenAILLMClient
from autonomous_support_agent.adapters.mcp import (
    MCPToolClient,
    create_retail_mcp_server,
)
from autonomous_support_agent.adapters.tau2.agent_adapter import Tau2AgentAdapter
from autonomous_support_agent.adapters.tau2.tool_client import Tau2EnvToolClient
from autonomous_support_agent.config import AppSettings
from autonomous_support_agent.evals.metrics import TrialOutcome, summarize_outcomes
from autonomous_support_agent.evals.splits import SplitName, select_tasks
from autonomous_support_agent.ports import ToolClient

ToolBackend = Literal["direct", "mcp"]

logger = logging.getLogger(__name__)

def _expects_escalation(task: Any) -> bool:
    """Check whether the task's ground-truth actions include a human transfer."""
    criteria = getattr(task, "evaluation_criteria", None)
    actions = getattr(criteria, "actions", None) or []
    return any(getattr(a, "name", "") == "transfer_to_human_agents" for a in actions)


async def _run_single_trial_async(
    *,
    settings: AppSettings,
    task: Any,
    trial_idx: int,
    trials: int,
    expected_esc: bool,
    user_llm: str,
    max_steps: int,
    tool_backend: ToolBackend,
) -> TrialOutcome:
    """Execute one isolated trial with its MCP session owned by a single task."""
    aeloop = asyncio.get_running_loop()
    env = get_environment()

    async with AsyncExitStack() as stack:
        llm_client = OpenAILLMClient(settings)
        stack.push_async_callback(llm_client.aclose)

        if tool_backend == "mcp":
            mcp_server = create_retail_mcp_server(env)
            mcp_client = await stack.enter_async_context(Client(mcp_server))
            tool_client: ToolClient = MCPToolClient(mcp_client)
        else:
            tool_client = Tau2EnvToolClient(env)

        agent = Tau2AgentAdapter(
            llm_client=llm_client,
            tool_client=tool_client,
            tools=env.get_tools(),
            domain_policy=env.get_policy(),
            max_steps=settings.max_agent_steps,
            aeloop=aeloop,
        )
        user = UserSimulator(
            tools=env.get_user_tools() if env.user_tools is not None else None,
            instructions=str(task.user_scenario),
            llm=user_llm,
            llm_args={"temperature": 0.0},
        )
        orchestrator = Orchestrator(
            domain="retail",
            agent=agent,
            user=user,
            environment=env,
            task=task,
            max_steps=max_steps,
        )

        started = time.perf_counter()
        simulation = await asyncio.to_thread(orchestrator.run)
        elapsed_ms = (time.perf_counter() - started) * 1000.0

    agent_state = getattr(orchestrator, "agent_state", None)
    graded_simulation = (
        simulation.model_copy(update={"messages": agent_state.tau2_transcript})
        if agent_state is not None and agent_state.tau2_transcript
        else simulation
    )
    reward_info = evaluate_simulation(
        simulation=graded_simulation,
        task=task,
        evaluation_type=EvaluationType.ALL,
        solo_mode=False,
        domain="retail",
        communicate_scoring=CommunicateScoring(),
    )
    passed = reward_info.reward >= 1.0 - 1e-6

    outcome = TrialOutcome(
        task_id=str(task.id),
        trial_index=trial_idx,
        passed=passed,
        tool_calls_total=getattr(agent_state, "tool_calls_total", 0),
        tool_calls_valid=getattr(agent_state, "tool_calls_valid", 0),
        escalated=getattr(agent_state, "escalated", False),
        expected_escalation=expected_esc,
        latency_ms=elapsed_ms,
    )
    status = "PASS" if passed else "FAIL"
    logger.debug(
        "\n=== DONE | task=%s | reward=%.2f | outer_turns=%d | outer_steps=%d | tools=%d/%d | latency=%.0fms ===\n",
        task.id,
        reward_info.reward,
        getattr(agent_state, "outer_turn", 0),
        len(simulation.messages or []),
        outcome.tool_calls_valid,
        outcome.tool_calls_total,
        elapsed_ms,
    )
    print(
        f"[{status}] task={task.id} trial={trial_idx + 1}/{trials} "
        f"reward={reward_info.reward:.2f} latency={elapsed_ms:.0f}ms",
        flush=True,
    )
    return outcome


def _run_single_trial(
    *,
    settings: AppSettings,
    task: Any,
    trial_idx: int,
    trials: int,
    expected_esc: bool,
    user_llm: str,
    max_steps: int,
    tool_backend: ToolBackend,
) -> TrialOutcome:
    """ThreadPoolExecutor entrypoint owning one event loop per trial."""
    return asyncio.run(
        _run_single_trial_async(
            settings=settings,
            task=task,
            trial_idx=trial_idx,
            trials=trials,
            expected_esc=expected_esc,
            user_llm=user_llm,
            max_steps=max_steps,
            tool_backend=tool_backend,
        )
    )


def run_retail_eval(
    *,
    settings: AppSettings,
    split: SplitName = "smoke",
    trials: int = 1,
    user_llm: str = "gpt-4o-mini",
    max_steps: int = 100,
    max_workers: int = 5,
    tool_backend: ToolBackend = "mcp"
) -> tuple[list[TrialOutcome], dict[str, float]]:
    """Execute `trials` independent runs per task concurrently on the selected split."""
    tasks = select_tasks(get_tasks(), split)
    jobs = [
        (task, trial_idx, _expects_escalation(task))
        for task in tasks
        for trial_idx in range(trials)
    ]

    outcomes: list[TrialOutcome] = []
    error_count = 0

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        future_to_job = {
            pool.submit(
                _run_single_trial,
                settings=settings,
                task=task,
                trial_idx=trial_idx,
                trials=trials,
                expected_esc=expected_esc,
                user_llm=user_llm,
                max_steps=max_steps,
                tool_backend=tool_backend,
            ): (task, trial_idx, expected_esc)
            for task, trial_idx, expected_esc in jobs
        }

        for future in as_completed(future_to_job):
            task, trial_idx, expected_esc = future_to_job[future]
            exc = future.exception()
            if exc is not None:
                error_count += 1
                print(
                    f"[ERROR] task={task.id} trial={trial_idx + 1}/{trials} "
                    f"exception={type(exc).__name__}: {exc}",
                    flush=True,
                )
                # Fail-closed so crashed trials never silently inflate pass^k
                outcomes.append(
                    TrialOutcome(
                        task_id=str(task.id),
                        trial_index=trial_idx,
                        passed=False,
                        tool_calls_total=0,
                        tool_calls_valid=0,
                        escalated=False,
                        expected_escalation=expected_esc,
                        latency_ms=0.0,
                    )
                )
                continue

            outcomes.append(future.result())

    summary = summarize_outcomes(outcomes)
    if error_count:
        summary["trial_error_count"] = float(error_count)
    return outcomes, summary


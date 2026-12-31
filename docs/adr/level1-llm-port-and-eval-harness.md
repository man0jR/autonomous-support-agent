# ADR: Direct OpenAI Responses API Port, Pydantic Graph State, and Isolated `tau2-bench` Eval Harness


- **Level:** Level 1 (Minimal ReAct Agent + Retail Baseline)

## Context
Level 1 required wiring a working ReAct loop, connecting `gpt-6-luna` for multi-turn tool calling, and establishing a reproducible `tau2-bench` Retail baseline (`pass^1`, `pass^2`, `pass^4`) without coupling core orchestration to OpenAI, LangChain message classes, or benchmark internals.

During implementation, three concrete constraints surfaced:
1. OpenAI's Chat Completions API rejects `reasoning_effort != "none"` when function tools are attached, and running with `reasoning_effort="none"` produced high variance and `0.741` tool validity.
2. LangGraph's `StateGraph` type bound (`StateLike`) rejected `TypedDict` under `ty`, and storing LangChain `BaseMessage` objects in state would couple future PostgreSQL checkpoints (Level 3) to `langchain-core` class versions.
3. `tau2-bench` pulls in heavy evaluation-only dependencies (`litellm`, benchmark datasets) that must not ship in production Cloud Run containers, and running 60 sequential trials (15 tasks × 4 trials) took ~45 minutes.

## Decisions
1. **Direct `openai.AsyncOpenAI` (`/v1/responses`) behind `LLMClient` port:**
   - Isolate the `openai` SDK strictly inside `adapters/llm/openai_client.py`.
   - Use `/v1/responses` so `reasoning={"effort": "medium"}` works across tool turns (raising `tool_validity_rate` from `0.741` to `1.000`).
   - Support `parallel_tool_calls` via config (`LLM_PARALLEL_TOOL_CALLS`), while enforcing in `react_graph.py` that only `READ_ONLY` tools execute concurrently (`asyncio.gather`) and write tools remain serialized.
2. **Pydantic `BaseModel` (`AgentState`) with plain JSON `messages`:**
   - Use a Pydantic `BaseModel` for `AgentState` to satisfy `ty` statically and validate state updates at runtime.
   - Keep `messages` as plain `dict[str, Any]` entries so Level 3 PostgreSQL checkpoints remain framework-agnostic.
3. **Isolated `tau2-bench` (`--optional eval`) + Concurrent Fail-Closed Runner:**
   - Package `tau2-bench` under `[project.optional-dependencies].eval` and keep benchmark data (`./data`) gitignored so production builds (`uv sync --no-dev`) stay lean.
   - Run evaluation trials concurrently via `ThreadPoolExecutor(max_workers=5)` with one `asyncio.Runner` and `OpenAILLMClient` per worker thread (preventing `httpx` event-loop closure errors on Windows).
   - Record unrecoverable trial exceptions fail-closed as `passed=False` alongside `trial_error_count` so infrastructure failures never silently inflate `pass^k`.

## Consequences
- **Positive:** Swapping LLM providers requires only a single sibling adapter; Postgres checkpoints stay clean; `exp-000` Dev baseline (`pass^1=0.650`, `pass^4=0.400`, `tool_val=1.000`) runs in ~10 minutes.
- **Trade-off:** Token streaming in Level 5 (FastAPI SSE) will require an explicit `stream()` method on `LLMClient` and LangGraph `get_stream_writer()` instead of LangChain's automatic `stream_mode="messages"`.

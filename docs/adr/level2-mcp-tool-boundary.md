# ADR-002: MCP v2 Tool Boundary

## Context
In Level 1 (`exp-001`), `react_graph.py` executed Retail tools through `Tau2EnvToolClient`, which called `tau2-bench`'s Python `Environment` directly in-process. To decouple the agent from any specific tool runtime and prepare for external/remote tool servers in production, we need a standard protocol boundary without modifying `domain/` or `graph/react_graph.py`.

## Decision
1. **MCP Python SDK v2 (`Server` + `Client`):**
   - Implemented `create_retail_mcp_server(env)` in `adapters/mcp/retail_server.py` using MCP v2's low-level `Server` (`on_list_tools`, `on_call_tool`), dynamically reflecting `tau2-bench` Retail tool schemas.
   - Tool execution errors return `CallToolResult(is_error=True, ...)` so the LLM can read the error and recover, rather than raising opaque JSON-RPC protocol errors.
   - Implemented `MCPToolClient` in `adapters/mcp/client.py` behind the existing `ToolClient` port (`list_tools`, `call_tool`).

2. **In-Process Transport for Evals (`mcp.Client(server)`):**
   - `evals/runner.py` exposes `--tool-backend direct|mcp` (default `mcp`), connecting `MCPToolClient` to the per-trial `Server` over MCP v2's in-process transport. This avoids spawning 60+ stdio subprocesses on Windows while still exercising the full JSON-RPC serialization and schema boundary.
   - Because `MCPToolClient` wraps a transport-agnostic `mcp.Client`, swapping to `stdio` or Streamable HTTP in Level 5 requires zero changes to `domain/` or `graph/`.

3. **Cancel-Scope Safe Concurrency:**
   - `mcp.Client` relies on `anyio` cancel scopes that must enter and exit in the same `asyncio.Task`.
   - `_run_single_trial_async` owns a single event loop and `AsyncExitStack` per trial, offloading `tau2`'s synchronous `Orchestrator.run()` via `asyncio.to_thread(...)` while `Tau2AgentAdapter` schedules `graph.ainvoke(...)` back onto the loop via `asyncio.run_coroutine_threadsafe(..., aeloop)`.

## Consequences
- **Positive:** Zero changes to `domain/` or `graph/react_graph.py`; ~1.2–5.9 ms per-tool overhead in-process; clean path to remote MCP servers.
- **Trade-off:** Adds a thread-to-loop bridge (`asyncio.to_thread` + `run_coroutine_threadsafe`) inside the `tau2-bench` harness.

## Verification
- Unit & lifecycle tests (`tests/unit/test_mcp_boundary.py`): `tools/list`, `tools/call`, `is_error=True` propagation, and cross-thread `AsyncExitStack` teardown.
- Smoke parity check (`--split smoke --trials 1 --tool-backend mcp --verbose`): `tool_validity_rate = 1.000`, `0` trial errors, verified `[mcp:client]` traces. Full 60-trial Dev run intentionally skipped for this pure transport refactor.

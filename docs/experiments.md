# Experiment Log (`tau2-bench` Retail)

| Run ID | Level | Change Introduced | Hypothesis (Why Add It?) | Split | pass^1 | pass^2 | pass^4 | Tool Val | Esc (FP/FN) | Verdict |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `exp-000` | L1 | Minimal ReAct baseline (`gpt-6-luna`, `/v1/responses`, `reasoning=medium`, `parallel_tool_calls=True`, `max_steps=100`) | Establish an unoptimized, schema-valid baseline with reasoning enabled across tool turns so all future architectural and policy changes are measured against a real `pass^4` floor. | Dev (15×4) | 0.650 | 0.511 | 0.400 | 1.000 | 0.133 (0.000/0.000) | Baseline locked |

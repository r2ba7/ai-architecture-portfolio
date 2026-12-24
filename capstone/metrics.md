# Metrics matrix

Written by `poc/evals/scripts/metrics_matrix.py` from the latest run of each test in MLflow. Don't edit it by hand.

| Component | Score | Gate | Tests | Faithful | Relevant | Complete | P50 (s) | P95 (s) | Budget (s) | LLM calls | Tokens in | Tokens cached | Tokens out | Context P95 | KV P95 (MiB) | Cost ($) | Failed steps | Measured |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Input agent | 82.0% | 82.0% | 100 | – | – | – | 1.92 | 7.45 | 10 | 1.46 | 2,687 | 2,262 | 116 | 2,339 | 73 | 0.00022 | 0 | 2026-12-24 11:39 |
| Document agent | 90.0% | 90.0% | 100 | 80.9% | 0.83 | 90.0% | 6.62 | 12.6 | 15 | 1.68 | 2,598 | 325 | 267 | 2,533 | 79 | 0.00025 | 0 | 2026-12-23 21:21 |
| SQL agent | 84.0% | 84.0% | 100 | 89.5% | 0.88 | 89.2% | 7.17 | 15.84 | 18 | 3.44 | 4,688 | 3,216 | 312 | 2,528 | 79 | 0.00041 | – | 2026-12-23 22:59 |
| Combiner | 87.0% | 87.0% | 100 | – | – | – | 2.12 | 3.1 | 6 | 1 | 372 | 218 | 86 | 598 | 19 | 0.00004 | 0 | 2026-12-23 23:49 |
| Judges of the two agents | 95.0% | – | 100 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | 2026-12-23 22:45 |
| Whole system, routing | 85.0% | 82.5% | 40 | – | – | – | 6.31 | 18.48 | 30 | 3.83 | 5,208 | 3,570 | 327 | 2,275 | 71 | 0.00045 | 2 | 2026-12-24 11:45 |
| Whole system, answers | 73.5% | – | 34 | – | – | – | 6.31 | 18.48 | 30 | 3.83 | 5,208 | 3,570 | 327 | 2,275 | 71 | 0.00045 | 2 | 2026-12-24 11:45 |
| Whole system, routing and answers | 75.0% | – | 40 | – | – | – | 6.31 | 18.48 | 30 | 3.83 | 5,208 | 3,570 | 327 | 2,275 | 71 | 0.00045 | 2 | 2026-12-24 11:45 |

- **Score**: share of test cases that are right. **Gate**: the minimum for a release (`poc/evals/gates/release_gates.json`).
- **Faithful, Relevant, Complete**: from the judges, offline, on the answers of the component's run: share of answers whose every statement is in the context, how well they fit the question (0 to 1), and share with every part answered. The judges' time is in none of the other columns.
- **P50, P95**: time per question of the whole component. **Budget**: proposed limit for P95.
- **Tokens, LLM calls, cost**: average per question; cost is estimated as if the model were hosted.
- **Context (tokens), KV**: what one call on Qwen holds in the GPU cache, P95.
- **–**: not measured in the latest run.

## Time per step

| Component | Step | P50 (s) | P95 (s) |
|---|---|---:|---:|
| Input agent | input_agent_whole | 1.92 | 7.45 |
| Input agent | input_agent | 1.88 | 7.42 |
| Document agent | write_answer | 3.82 | 7.21 |
| Document agent | verify_answer | 3.49 | 6.87 |
| Document agent | question | 0.13 | 0.15 |
| Document agent | quotes_and_numbers | 0.00 | 0.00 |
| SQL agent | repair | 3.71 | 10.12 |
| SQL agent | check_results | 2.38 | 8.00 |
| SQL agent | write_query | 2.73 | 6.72 |
| SQL agent | write_answer | 0.84 | 3.97 |
| SQL agent | plan | 2.36 | 3.79 |
| SQL agent | database | 0.01 | 1.98 |
| SQL agent | customer_check | 1.10 | 1.42 |
| SQL agent | more_tables | 0.90 | 1.01 |
| SQL agent | names | 0.00 | 0.01 |
| Combiner | combine | 2.12 | 3.10 |
| Whole system, routing | verify_answer | 5.54 | 11.53 |
| Whole system, routing | sql_part | 2.52 | 10.61 |
| Whole system, routing | sql_agent | 2.47 | 9.79 |
| Whole system, routing | write_answer | 5.54 | 9.50 |
| Whole system, routing | sql_planner | 2.88 | 4.76 |
| Whole system, routing | combine_whole | 2.29 | 4.70 |
| Whole system, routing | combine | 2.29 | 4.69 |
| Whole system, routing | input_agent_whole | 1.56 | 3.07 |
| Whole system, routing | input_agent | 1.50 | 3.04 |
| Whole system, routing | question | 0.15 | 0.36 |
| Whole system, routing | compare | 0.22 | 0.30 |
| Whole system, routing | similar_question | 0.10 | 0.16 |
| Whole system, routing | prompt_injection | 0.03 | 0.03 |
| Whole system, routing | sql_query | 0.01 | 0.03 |
| Whole system, routing | quotes_and_numbers | 0.00 | 0.00 |

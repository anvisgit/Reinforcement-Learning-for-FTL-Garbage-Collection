# Patch notes

| Audit item | Change |
| --- | --- |
| RL candidate truncation | Sort by invalid pages descending, then expose the best 32 candidates to PPO. |
| Evaluation policy | Add deterministic argmax inference; keep sampling for training. |
| Transition rewards | Apply each delayed reward to its preceding action and preserve the last real transition on shutdown. |
| Benchmark seeds | Separate workload and GC RNG streams; support paired seeded runs, defaulting to five baseline seeds; report WAF mean and sample standard deviation. |
| Training workload | Match each episode to the full 39,168-write evaluation workload so training and evaluation see the same horizon. |
| Held-out evaluation | Added a seed-sweep runner, deterministic candidate-zero sanity check, Torch/NumPy seeding, configurable entropy, workload, fullness, and wear-penalty settings. |
| Workload and wear study | Added a rotating hot set, cost-benefit baseline, and per-block erase-count SD/range in simulator output and CSVs. |
| C socket framing | Loop until full frames are sent and received; terminate with an explicit one-way shutdown frame. |
| Linux results directory | Use the two-argument POSIX `mkdir` form. |
| GC relocation failure | Check relocation capacity before moving any pages, and reject worn-out victims. |
| Documentation and stale data | Correct the TCP, feature-order, and reward descriptions; remove the mismatched old result snapshot. |

Python syntax parsing, C compilation/linking, and the candidate-zero equivalence check passed. Completed 100 full-length training episodes and held-out evaluations at 1×, 2×, and 3× fullness. The 3× sweep uses 20 seeds; the shorter fullness spot checks use five seeds each. Refreshed results are recorded under `results/evaluation/`.

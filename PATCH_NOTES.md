# Patch notes

| Audit item | Change |
| --- | --- |
| RL candidate truncation | Sort by invalid pages descending, then expose the best 32 candidates to PPO. |
| Evaluation policy | Add deterministic argmax inference; keep sampling for training. |
| Transition rewards | Apply each delayed reward to its preceding action and preserve the last real transition on shutdown. |
| Benchmark seeds | Separate workload and GC RNG streams; support paired seeded runs, defaulting to five baseline seeds; report WAF mean and sample standard deviation. |
| Training workload | Raise the default episode length to 20,000 writes so episodes reach GC decisions and produce PPO transitions. |
| C socket framing | Loop until full frames are sent and received; terminate with an explicit one-way shutdown frame. |
| Linux results directory | Use the two-argument POSIX `mkdir` form. |
| GC relocation failure | Check relocation capacity before moving any pages, and reject worn-out victims. |
| Documentation and stale data | Correct the TCP, feature-order, and reward descriptions; remove the mismatched old result snapshot. |

Python syntax parsing and a deterministic PPO action check passed. All four C translation units compiled and linked with the portable Zig compiler. The five-seed baselines and 100-episode training run completed, followed by deterministic PPO evaluation on the same five seeds. See `results/comparison.md` for measured results.

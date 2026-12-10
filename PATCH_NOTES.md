# Patch notes

| Audit item | Change |
| --- | --- |
| RL candidate truncation | Sort by invalid pages descending, then expose the best 32 candidates to PPO. |
| Evaluation policy | Add deterministic argmax inference; keep sampling for training. |
| Transition rewards | Apply each delayed reward to its preceding action and preserve the last real transition on shutdown. |
| Benchmark seeds | Separate workload and GC RNG streams; support paired seeded runs, defaulting to five baseline seeds; report WAF mean and sample standard deviation. |
| C socket framing | Loop until full frames are sent and received; terminate with an explicit one-way shutdown frame. |
| Linux results directory | Use the two-argument POSIX `mkdir` form. |
| GC relocation failure | Check relocation capacity before moving any pages, and reject worn-out victims. |
| Documentation and stale data | Correct the TCP, feature-order, and reward descriptions; remove the mismatched old result snapshot. |

Python syntax parsing succeeded. Python 3.10 and PyTorch are available, but no Make/GCC/Clang C toolchain is installed, so the simulator cannot be built here. That prevents running the benchmark and retraining PPO; fresh benchmark CSVs and an empirical before/after WAF comparison remain to be generated on a machine with a C toolchain.

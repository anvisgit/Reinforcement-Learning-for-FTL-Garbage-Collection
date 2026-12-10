# Held-out workload and fullness study

Training used 100 shifting-hot episodes, 39,168 writes per episode, seeds 1–100, entropy coefficient 0.001, and wear lambda 0.1. Evaluation seeds do not overlap training. The 3× comparison uses held-out seeds 101–120; the 1× and 2× spot checks use seeds 121–130. WAF entries are mean ± sample SD; erase SD is the mean population SD of per-block erase counts across all 256 blocks.

| Fullness | Policy | Seeds | WAF mean ± SD | Mean erase SD | Paired Δ WAF vs greedy |
| --- | --- | ---: | ---: | ---: | ---: |
| 1x | greedy | 5 | 1.000000 ± 0.000000 | 0.000000 | 0.000000 |
| 1x | random | 5 | 1.000000 ± 0.000000 | 0.000000 | 0.000000 |
| 1x | cost_benefit | 5 | 1.000000 ± 0.000000 | 0.000000 | 0.000000 |
| 1x | ppo | 5 | 1.000000 ± 0.000000 | 0.000000 | 0.000000 |
| 2x | greedy | 5 | 1.354442 ± 0.005246 | 0.581605 | 0.000000 |
| 2x | random | 5 | 1.898629 ± 0.036453 | 1.146270 | 0.544187 |
| 2x | cost_benefit | 5 | 1.362776 ± 0.005367 | 0.486438 | 0.008333 |
| 2x | ppo | 5 | 1.353454 ± 0.006310 | 0.547704 | -0.000988 |
| 3x | greedy | 20 | 1.866658 ± 0.014991 | 0.767389 | 0.000000 |
| 3x | random | 20 | 2.891005 ± 0.049780 | 1.727455 | 1.024348 |
| 3x | cost_benefit | 20 | 1.856583 ± 0.012654 | 0.517501 | -0.010074 |
| 3x | ppo | 20 | 1.855567 ± 0.014093 | 0.686244 | -0.011091 |

Candidate-zero sanity check: maximum absolute WAF difference from C greedy was 0.00000000. At 1× fullness there were no GC decisions, so those WAF values are only a no-GC control.

Training diagnostics averaged 915.3 GC decisions per episode, greedy-match 0.039, and entropy 3.4540.

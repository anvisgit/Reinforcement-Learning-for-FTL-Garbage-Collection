# Seeded benchmark and PPO evaluation

Greedy and random used five paired workload seeds (1–5), each with 39,168 host writes. PPO used the same seeds and full workload after 100 training episodes of 20,000 writes each. PPO evaluation was deterministic (argmax). Values are mean WAF ± sample standard deviation across seeds.

| Policy | Mean WAF | Sample SD |
| --- | ---: | ---: |
| greedy | 1.1851 | 0.0020 |
| random | 1.5377 | 0.0279 |
| ppo | 1.2373 | 0.0043 |

PPO was 4.4% above greedy WAF and 19.5% below random WAF. The training log averaged 98.7 GC decisions, reward 83.9080, entropy 3.4656 (maximum for 32 actions is 3.4657), and greedy-match fraction 0.031 per episode. The policy improved over random but did not learn to match greedy; the near-maximum entropy and low greedy-match rate indicate the PPO policy remained diffuse after this budget.

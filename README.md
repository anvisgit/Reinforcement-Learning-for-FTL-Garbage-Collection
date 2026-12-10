# Reinforcement Learning for FTL Garbage Collection

This project compares greedy, random, and PPO victim selection in a page-mapped flash translation layer simulator. The C benchmark communicates with the Python agent over a fixed-size TCP frame on loopback port 5555.

## Build and compare baselines

Requirements: GCC or Clang, Make, Python 3, NumPy, and PyTorch.

```bash
make
./ftl_bench --seeds 5 --seed 1
```

The baseline run evaluates greedy, random, and age-weighted cost-benefit selection on the same five seeded workloads. `results/summary.csv` records WAF and erase-count spread; `results/waf_curves.csv` records both over time. Select a workload with `--workload hotcold|shifting_hot|random|sequential` and a fullness level with `--n-writes 13056`, `26112`, or `39168` (1×, 2×, or 3× the logical capacity). Use `--seed N` and `--seeds N` to control paired runs.

## Train PPO

The training loop starts one simulator process per episode, increases the seed each episode, performs one PPO update from that episode's transitions, and saves checkpoints. The defaults use 100 full-length shifting-hot episodes and entropy coefficient 0.001:

```bash
python scripts/train_loop.py --episodes 100 --n-writes 39168 --seed 1 --workload shifting_hot --entropy-coef 0.001 --wear-lambda 0.1 --save results/ppo_model.pt
```

Training seeds are 1–100. The log records reward, WAF, entropy, chosen invalid-page ratio, candidate count, and greedy-match rate in `results/training_log.csv`. The reward is negative copied-page fraction plus a wear penalty proportional to the change in erase-count SD; `--wear-lambda 0` disables that penalty. Try `--entropy-coef 0.01`, `0.001`, and `0` as separate runs.

## Evaluate a trained policy

Run a paired held-out evaluation. Seeds 101–120 do not overlap the default training seeds:

```bash
python scripts/eval_sweep.py --start-seed 101 --seeds 20 --workload shifting_hot --n-writes 39168 --wear-lambda 0.1 --model results/ppo_model.pt
```

To compare fullness levels, repeat with `--n-writes 13056`, `26112`, and `39168`. The sweep runs paired greedy, random, cost-benefit, PPO, and candidate-zero sanity results. Candidate zero should match greedy exactly; the sweep stops if it does not. Evaluation uses deterministic argmax. Training samples from the policy distribution.

The cost-benefit baseline scores each candidate using invalid fraction × age divided by valid fraction. Wear statistics include population SD, minimum, and maximum erase count across all physical blocks.

## Results

The held-out shifting-hot results are in `results/evaluation/`. At 3× fullness across seeds 101–120, greedy averaged WAF 1.8667 and erase-count SD 0.7674; cost-benefit averaged 1.8566 and 0.5175; PPO averaged 1.8556 and 0.6862. PPO’s WAF improvement over greedy was small (0.0111), while cost-benefit had the lowest erase spread. At 2×, PPO was nearly tied with greedy; at 1×, the workload triggered no GC, so that row is only a control. Candidate-zero matched C greedy exactly. See [`results/evaluation/comparison.md`](results/evaluation/comparison.md) for all fullness levels and [`results/evaluation/matrix.csv`](results/evaluation/matrix.csv) for the numeric table.

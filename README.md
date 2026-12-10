# Reinforcement Learning for FTL Garbage Collection

This project compares greedy, random, and PPO victim selection in a page-mapped flash translation layer simulator. The C benchmark communicates with the Python agent over a fixed-size TCP frame on loopback port 5555.

## Build and compare baselines

Requirements: GCC or Clang, Make, Python 3, NumPy, and PyTorch.

```bash
make
./ftl_bench --seeds 5 --seed 1
```

The baseline run evaluates greedy and random selection on the same five seeded workloads. `results/summary.csv` contains each seed and the mean and sample standard deviation of WAF for each policy. `results/waf_curves.csv` contains per-seed WAF curves. Use `--seed N` to choose the first seed and `--seeds N` to choose the number of paired runs (1–50).

## Train PPO

The training loop starts one simulator process per episode, increases the seed each episode, performs one PPO update from that episode's transitions, and saves checkpoints. It defaults to 100 episodes:

```bash
python scripts/train_loop.py --episodes 100 --n-writes 6000 --save results/ppo_model.pt
```

Training logs reward, WAF, entropy, candidate count, and the fraction of actions matching greedy in `results/training_log.csv`.

## Evaluate a trained policy

In terminal 1, start the RL simulator with the evaluation seed:

```bash
./ftl_bench --rl --seed 1
```

In terminal 2, connect the trained model in deterministic inference mode:

```bash
python scripts/eval_ppo.py results/ppo_model.pt
```

Evaluation takes the highest-logit action. Training samples from the policy distribution. PPO maximizes the selected victim's invalid-page fraction, a dense signal correlated with lower relocation cost.

## Results

The checked-in CSVs are generated artifacts and may reflect an earlier code version. Regenerate them with the seeded baseline command before comparing results. PPO results depend on the checkpoint, episode budget, and evaluation seed; report the seed and training settings with any comparison.

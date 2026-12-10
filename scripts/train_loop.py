

import argparse
import os
import subprocess
import sys
import time
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from ipc_client import connect
from ppo_agent import PPOPolicy, PPOTrainer, RolloutBuffer
from train_ppo import run_episode

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN_CANDIDATES = [
    os.path.join(ROOT, "ftl_bench.exe"),
    os.path.join(ROOT, "ftl_bench"),
]
BIN = next((p for p in BIN_CANDIDATES if os.path.exists(p)), BIN_CANDIDATES[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--n-writes", type=int, default=39168,
                    help="host writes per training episode; match the evaluation workload")
    ap.add_argument("--save", type=str, default="model.pt")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workload", choices=["hotcold", "shifting_hot", "random", "sequential"],
                    default="shifting_hot")
    ap.add_argument("--entropy-coef", type=float, default=0.001)
    ap.add_argument("--wear-lambda", type=float, default=0.0)
    ap.add_argument("--log", type=str, default="results/training_log.csv")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.log) or ".", exist_ok=True)
    log_f = open(args.log, "w")
    log_f.write("episode,seed,reward,steps,final_waf,greedy_match,chosen_invalid,avg_candidates,policy_loss,value_loss,entropy,time_s\n")

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    policy  = PPOPolicy()
    trainer = PPOTrainer(policy, ent_coef=args.entropy_coef)

    env = os.environ.copy()
    env["FTL_N_WRITES"] = str(args.n_writes)
    env["FTL_WORKLOAD"] = args.workload
    env["FTL_WEAR_LAMBDA"] = str(args.wear_lambda)
    env["FTL_SKIP_BASELINES"] = "1"

    for ep in range(args.episodes):
        t0 = time.time()
        episode_seed = args.seed + ep
        env["FTL_SEED"] = str(episode_seed)
        proc = subprocess.Popen([BIN, "--rl", "--seed", str(episode_seed)], cwd=ROOT, env=env,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True)
        time.sleep(0.3)  # let C side open the TCP listener

        try:
            frame = connect(retries=50, delay=0.05)
        except RuntimeError as e:
            print(f"Episode {ep}: connection failed: {e}")
            proc.kill()
            continue

        buf, ep_reward, steps, greedy_match, chosen_invalid = run_episode(
            policy, frame, collect=True)
        frame.close()

        stdout, _ = proc.communicate(timeout=10)
        dt = time.time() - t0

        # extract final WAF from C stdout
        final_waf = None
        for line in stdout.splitlines():
            if "ppo" in line and "WAF=" in line:
                try:
                    final_waf = float(line.split("WAF=")[1].split()[0])
                except (IndexError, ValueError):
                    pass

        if buf is not None and len(buf) > 1:
            n_cands_seen = [int(m.sum().item()) for m in buf.masks]
            avg_cand = sum(n_cands_seen) / len(n_cands_seen)
            stats = trainer.update(buf)
            stats["avg_cand"] = avg_cand
        else:
            stats = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "avg_cand": 0}

        waf_str = f"{final_waf:.4f}" if final_waf is not None else "NA"
        print(f"Ep {ep+1:3d}/{args.episodes}  steps={steps:5d}  "
              f"reward={ep_reward:8.4f}  WAF={waf_str}  "
              f"p_loss={stats['policy_loss']:.4f}  "
              f"v_loss={stats['value_loss']:.4f}  "
              f"ent={stats['entropy']:.4f}  greedy={greedy_match:.3f}  "
              f"chosen_invalid={chosen_invalid:.3f}  "
              f"avg_cand={stats.get('avg_cand',0):.1f}  ({dt:.1f}s)")

        log_f.write(f"{ep+1},{episode_seed},{ep_reward},{steps},{final_waf if final_waf else ''},{greedy_match},{chosen_invalid},{stats.get('avg_cand', 0)},"
                    f"{stats['policy_loss']},{stats['value_loss']},"
                    f"{stats['entropy']},{dt}\n")
        log_f.flush()

        if (ep + 1) % 5 == 0 or ep == args.episodes - 1:
            torch.save(policy.state_dict(), args.save)
            print(f"  [checkpoint saved to {args.save}]")

    log_f.close()
    torch.save(policy.state_dict(), args.save)
    print(f"\nTraining complete. Final model saved to {args.save}")


if __name__ == "__main__":
    main()

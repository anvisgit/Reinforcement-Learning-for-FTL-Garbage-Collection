"""
eval_ppo.py — runs the trained PPO policy in pure inference mode
against the C simulator for the final benchmark comparison.
"""
import argparse
import os
import sys
import torch

sys.path.insert(0, os.path.dirname(__file__))
from ipc_client import connect
from ppo_agent import PPOPolicy
from train_ppo import run_episode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="results/ppo_model.pt")
    ap.add_argument("--greedy-action", action="store_true",
                    help="always choose candidate 0 to validate the candidate/action mapping")
    args = ap.parse_args()
    policy = None
    if not args.greedy_action:
        policy = PPOPolicy()
        policy.load_state_dict(torch.load(args.model, map_location="cpu", weights_only=True))
        policy.eval()
        print(f"Loaded trained policy from {args.model}")

    frame = connect()
    print("Connected. Running inference episode against full benchmark workload...")
    buf, ep_reward, steps, greedy_fraction, chosen_invalid = run_episode(
        policy, frame, collect=False, deterministic=True,
        greedy_action=args.greedy_action)
    print(f"Inference complete: steps={steps} cumulative_reward={ep_reward:.4f} "
          f"greedy_match={greedy_fraction:.3f} chosen_invalid={chosen_invalid:.3f}")
    frame.close()


if __name__ == "__main__":
    main()

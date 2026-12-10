"""
train_ppo.py — drives PPO training/inference over the C simulator's TCP bridge.

This script handles one simulator session. Use train_loop.py to restart the
simulator across episodes and update the policy after every episode.
"""

import argparse
import sys
import time
import torch

sys.path.insert(0, "scripts")
from ipc_client import connect, CMD_PICK, CMD_SHUTDOWN
from ppo_agent import PPOPolicy, PPOTrainer, RolloutBuffer, featurize


def run_episode(policy, frame, max_steps=100000, collect=True,
                deterministic=False, greedy_action=False):
    buf = RolloutBuffer() if collect else None
    steps = 0
    episode_reward = 0.0
    pending = None
    greedy_matches = 0
    chosen_invalid_sum = 0.0

    def finish_pending(reward, done):
        nonlocal episode_reward
        if pending is None:
            return
        episode_reward += reward
        if collect:
            buf.add(*pending, reward, float(done))

    while steps < max_steps:
        frame.wait_for_command()
        data = frame.read()

        if data["command"] == CMD_SHUTDOWN:
            finish_pending(data["reward"], True)
            break
        if data["command"] != CMD_PICK:
            frame.signal_done()
            continue

        g, c, m = featurize(data)
        g_b, c_b, m_b = g.unsqueeze(0), c.unsqueeze(0), m.unsqueeze(0)

        # The C frame carries the reward for the preceding action.
        finish_pending(data["reward"], False)
        if greedy_action:
            action = torch.zeros(1, dtype=torch.long)
            logp = torch.zeros(1)
            value = torch.zeros(1)
        else:
            action, logp, value = policy.act(g_b, c_b, m_b,
                                             deterministic=deterministic)
        action_idx = int(action.item())
        n_cand = data["n_cand"]
        action_idx = min(action_idx, n_cand - 1) if n_cand > 0 else 0
        victim_block = data["cand"][action_idx] if n_cand > 0 else 0
        if n_cand > 0:
            chosen_invalid_sum += float(data["features"][4 + action_idx * 5])

        frame.write_victim(victim_block)

        pending = (g, c, m, action.squeeze(0), logp.squeeze(0), value.item())
        # Candidate zero is the greedy choice because C sends candidates in
        # descending invalid-page order.
        greedy_matches += int(action_idx == 0)

        frame.signal_done()
        steps += 1

    return (buf, episode_reward, steps, greedy_matches / max(steps, 1),
            chosen_invalid_sum / max(steps, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", type=str, default=None)
    ap.add_argument("--load", type=str, default=None)
    ap.add_argument("--train", action="store_true",
                    help="run PPO updates; otherwise pure inference")
    args = ap.parse_args()

    policy = PPOPolicy()
    if args.load:
        policy.load_state_dict(torch.load(args.load))
        print(f"Loaded policy from {args.load}")

    trainer = PPOTrainer(policy) if args.train else None

    print("Connecting to FTL TCP bridge...")
    frame = connect()
    print("Connected. Waiting for simulator commands...")

    for ep in range(1):
        t0 = time.time()
        buf, ep_reward, steps, greedy_fraction, chosen_invalid = run_episode(
            policy, frame, collect=args.train)
        dt = time.time() - t0

        msg = (f"Episode {ep+1}: steps={steps} "
               f"reward={ep_reward:.4f} greedy_match={greedy_fraction:.3f} "
               f"chosen_invalid={chosen_invalid:.3f} time={dt:.2f}s")

        if args.train and buf is not None and len(buf) > 0:
            stats = trainer.update(buf)
            msg += f" policy_loss={stats['policy_loss']:.4f} " \
                   f"value_loss={stats['value_loss']:.4f} " \
                   f"entropy={stats['entropy']:.4f}"
        print(msg)

    if args.save:
        torch.save(policy.state_dict(), args.save)
        print(f"Saved policy to {args.save}")

    frame.close()


if __name__ == "__main__":
    main()

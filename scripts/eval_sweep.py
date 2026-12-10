"""Paired baseline and held-out PPO evaluation across explicit seeds."""
import argparse
import csv
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / ("ftl_bench.exe" if (ROOT / "ftl_bench.exe").exists() else "ftl_bench")


def read_rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_rows(path, fields, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start-seed", type=int, default=101,
                    help="first held-out evaluation seed")
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--workload", choices=["hotcold", "shifting_hot", "random", "sequential"],
                    default="shifting_hot")
    ap.add_argument("--n-writes", type=int, default=39168)
    ap.add_argument("--model", default="results/ppo_model.pt")
    ap.add_argument("--wear-lambda", type=float, default=0.0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.seeds < 2 or args.seeds > 50:
        ap.error("--seeds must be between 2 and 50")

    out = Path(args.out) if args.out else ROOT / "results" / "evaluation"
    out.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.pop("FTL_SKIP_BASELINES", None)
    env["FTL_WORKLOAD"] = args.workload
    env["FTL_WEAR_LAMBDA"] = str(args.wear_lambda)

    baseline_cmd = [str(BIN), "--seeds", str(args.seeds), "--seed", str(args.start_seed),
                    "--workload", args.workload, "--n-writes", str(args.n_writes)]
    baseline = subprocess.run(baseline_cmd, cwd=ROOT, env=env, capture_output=True,
                              text=True, check=True)
    (out / "baseline_stdout.txt").write_text(baseline.stdout, encoding="utf-8")
    baseline_summary = [r for r in read_rows(ROOT / "results/summary.csv")
                        if r["policy"] in ("greedy", "random", "cost_benefit")]
    baseline_curves = read_rows(ROOT / "results/waf_curves.csv")
    shutil.copy2(ROOT / "results/summary.csv", out / "baseline_summary.csv")

    evaluated = []
    curves = []
    for label in ("ppo", "greedy_action"):
        for seed in range(args.start_seed, args.start_seed + args.seeds):
            run_env = env.copy()
            run_env["FTL_SKIP_BASELINES"] = "1"
            run_env["FTL_SEED"] = str(seed)
            c = subprocess.Popen(
                [str(BIN), "--rl", "--seed", str(seed), "--workload", args.workload,
                 "--n-writes", str(args.n_writes)], cwd=ROOT, env=run_env,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            try:
                agent_cmd = [sys.executable, "scripts/eval_ppo.py"]
                if label == "greedy_action":
                    agent_cmd.append("--greedy-action")
                else:
                    agent_cmd += ["--model", args.model]
                agent = subprocess.run(agent_cmd, cwd=ROOT, env=run_env,
                                       capture_output=True, text=True, timeout=300)
                c_out, _ = c.communicate(timeout=60)
                if agent.returncode:
                    raise RuntimeError(agent.stderr or agent.stdout)
                (out / f"{label}_{seed}.log").write_text(
                    agent.stdout + "\n" + c_out, encoding="utf-8")
                row = next((r for r in read_rows(ROOT / "results/summary.csv")
                            if r["policy"] == "ppo" and int(r["seed"]) == seed), None)
                if row is None:
                    raise RuntimeError(f"Missing simulator summary for {label} seed {seed}")
                row["policy"] = label
                evaluated.append(row)
                for curve in read_rows(ROOT / "results/waf_curves.csv"):
                    if curve["policy"] == "ppo" and int(curve["seed"]) == seed:
                        curve["policy"] = label
                        curves.append(curve)
                print(f"{label} seed={seed} WAF={row['final_waf']} "
                      f"erase_sd={row['erase_sd']} range={row['erase_min']}..{row['erase_max']}")
            except Exception:
                if c.poll() is None:
                    c.kill()
                c.communicate()
                raise

    summary = baseline_summary + evaluated
    policies = ("greedy", "random", "cost_benefit", "greedy_action", "ppo")
    fields = ["policy", "seed", "final_waf", "total_gc_runs", "total_gc_copies",
              "erase_sd", "erase_min", "erase_max"]
    for policy in policies:
        subset = [r for r in summary if r["policy"] == policy]
        wafs = [float(r["final_waf"]) for r in subset]
        if not wafs:
            continue
        summary.append({"policy": f"{policy}_mean", "seed": "all",
                        "final_waf": f"{sum(wafs) / len(wafs):.6f}",
                        "total_gc_runs": "0", "total_gc_copies": "0",
                        "erase_sd": f"{sum(float(r['erase_sd']) for r in subset) / len(subset):.6f}",
                        "erase_min": str(min(int(r["erase_min"]) for r in subset)),
                        "erase_max": str(max(int(r["erase_max"]) for r in subset))})
        if len(wafs) > 1:
            mean = sum(wafs) / len(wafs)
            sd = (sum((w - mean) ** 2 for w in wafs) / (len(wafs) - 1)) ** 0.5
            summary.append({"policy": f"{policy}_stddev", "seed": "all",
                            "final_waf": f"{sd:.6f}", "total_gc_runs": "0",
                            "total_gc_copies": "0", "erase_sd": "0",
                            "erase_min": "0", "erase_max": "0"})
    write_rows(out / "summary.csv", fields, summary)
    write_rows(out / "waf_curves.csv", list(baseline_curves[0].keys()),
               baseline_curves + curves)

    # Exact equivalence check: choosing sorted candidate 0 must reproduce greedy.
    g = {int(r["seed"]): float(r["final_waf"]) for r in summary if r["policy"] == "greedy"}
    ga = {int(r["seed"]): float(r["final_waf"]) for r in summary if r["policy"] == "greedy_action"}
    errors = {s: abs(g[s] - ga[s]) for s in g.keys() & ga.keys()}
    max_error = max(errors.values(), default=0.0)
    (out / "comparison.md").write_text(
        f"# Held-out evaluation\n\nWorkload: `{args.workload}`; host writes: {args.n_writes}; "
        f"held-out seeds: {args.start_seed}–{args.start_seed + args.seeds - 1}; "
        f"wear lambda: {args.wear_lambda}.\n\n"
        f"Greedy-action sanity check maximum absolute WAF difference: {max_error:.8f}.\n\n"
        "Per-seed results and WAF curves are in the companion CSV files. "
        "The `erase_sd` columns report population SD across all physical blocks; "
        "min/max are erase counts across all blocks.\n",
        encoding="utf-8")
    if max_error > 1e-6:
        raise RuntimeError(f"candidate-0 sanity check failed (max WAF error {max_error})")
    print(f"Greedy-action sanity check max WAF error={max_error:.8f}")


if __name__ == "__main__":
    main()

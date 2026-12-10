"""Merge evaluation/fullness sweeps into the project summary artifacts."""
import csv
import shutil
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
EVAL = RESULTS / "evaluation"
levels = [("1x", "shifting_1x"), ("2x", "shifting_2x"), ("3x", "shifting_3x")]
policies = ("greedy", "random", "cost_benefit", "ppo")


def read(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


matrix = []
details = {}
for level, directory in levels:
    rows = read(EVAL / directory / "summary.csv")
    details[level] = rows
    greedy = {int(r["seed"]): float(r["final_waf"])
              for r in rows if r["policy"] == "greedy"}
    for policy in policies:
        subset = [r for r in rows if r["policy"] == policy]
        if not subset:
            continue
        waf = [float(r["final_waf"]) for r in subset]
        paired = [float(r["final_waf"]) - greedy[int(r["seed"])]
                  for r in subset if int(r["seed"]) in greedy]
        matrix.append({
            "fullness": level,
            "policy": policy,
            "seeds": len(subset),
            "waf_mean": f"{statistics.mean(waf):.6f}",
            "waf_sd": f"{statistics.stdev(waf) if len(waf) > 1 else 0:.6f}",
            "paired_delta_vs_greedy": f"{statistics.mean(paired):.6f}" if paired else "",
            "mean_erase_sd": f"{statistics.mean(float(r['erase_sd']) for r in subset):.6f}",
            "mean_erase_range": f"{statistics.mean(int(r['erase_max']) - int(r['erase_min']) for r in subset):.3f}",
        })

with (EVAL / "matrix.csv").open("w", newline="", encoding="utf-8") as f:
    fields = ["fullness", "policy", "seeds", "waf_mean", "waf_sd",
              "paired_delta_vs_greedy", "mean_erase_sd", "mean_erase_range"]
    writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(matrix)

training = read(RESULTS / "training_log.csv")
train_steps = statistics.mean(int(r["steps"]) for r in training)
train_greedy = statistics.mean(float(r["greedy_match"]) for r in training)
train_entropy = statistics.mean(float(r["entropy"]) for r in training)
with (EVAL / "comparison.md").open("w", encoding="utf-8", newline="\n") as f:
    f.write("# Held-out workload and fullness study\n\n")
    f.write("Training used 100 shifting-hot episodes, 39,168 writes per episode, seeds 1–100, entropy coefficient 0.001, and wear lambda 0.1. Evaluation seeds do not overlap training. The 3× comparison uses held-out seeds 101–120; the 1× and 2× spot checks use seeds 121–130. WAF entries are mean ± sample SD; erase SD is the mean population SD of per-block erase counts across all 256 blocks.\n\n")
    f.write("| Fullness | Policy | Seeds | WAF mean ± SD | Mean erase SD | Paired Δ WAF vs greedy |\n| --- | --- | ---: | ---: | ---: | ---: |\n")
    for row in matrix:
        f.write(f"| {row['fullness']} | {row['policy']} | {row['seeds']} | {row['waf_mean']} ± {row['waf_sd']} | {row['mean_erase_sd']} | {row['paired_delta_vs_greedy'] or '—'} |\n")
    sanity = []
    for level, rows in details.items():
        g = {int(r["seed"]): float(r["final_waf"]) for r in rows if r["policy"] == "greedy"}
        ga = {int(r["seed"]): float(r["final_waf"]) for r in rows if r["policy"] == "greedy_action"}
        sanity.extend(abs(g[s] - ga[s]) for s in g.keys() & ga.keys())
    f.write(f"\nCandidate-zero sanity check: maximum absolute WAF difference from C greedy was {max(sanity, default=0):.8f}. At 1× fullness there were no GC decisions, so those WAF values are only a no-GC control.\n\n")
    f.write(f"Training diagnostics averaged {train_steps:.1f} GC decisions per episode, greedy-match {train_greedy:.3f}, and entropy {train_entropy:.4f}.\n")

shutil.copy2(EVAL / "shifting_3x/summary.csv", RESULTS / "summary.csv")
shutil.copy2(EVAL / "shifting_3x/waf_curves.csv", RESULTS / "waf_curves.csv")
shutil.copy2(EVAL / "comparison.md", RESULTS / "comparison.md")
print("Wrote held-out fullness matrix; greedy-action max WAF error:", max(sanity, default=0))

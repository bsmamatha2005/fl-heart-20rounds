"""Compare FedAvg, FedProx and FedCurv: accuracy at chosen rounds, best/final, plot and CSV.

Usage:  python scripts\\compare.py --rounds 20
Needs the artifacts\\<algo>_r20_history.json files. If results_r20.json exists (from baselines.py),
the final metrics table is printed too.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fl_heart.data import artifact_dir

ap = argparse.ArgumentParser()
ap.add_argument("--rounds", type=int, default=20)
args = ap.parse_args()
R = args.rounds
ART = artifact_dir()
NAMES = {"fedavg": "FedAvg", "fedprox": "FedProx", "fedcurv": "FedCurv"}
COLORS = {"FedAvg": "#2a7fff", "FedProx": "#e8590c", "FedCurv": "#2f9e44"}

runs = {}
for key, label in NAMES.items():
    f = ART / f"{key}_r{R}_history.json"
    if not f.exists():
        print("missing:", f.name)
        continue
    h = json.loads(f.read_text())
    ev = h.get("evaluate_metrics_clientapp", {})
    rounds = sorted(int(r) for r in ev)
    runs[label] = {"rounds": rounds,
                   "acc": [ev[str(r)]["eval_acc"] * 100 for r in rounds],
                   "loss": [ev[str(r)]["eval_loss"] for r in rounds]}
if not runs:
    sys.exit(f"No history files found for {R} rounds in {ART}")

marks = [r for r in (1, 5, 10, 15, 20, 25, 30, 40, 50) if r <= R]
print(f"\nTest accuracy (%) at selected rounds, {R}-round runs")
print(f"{'Algorithm':<10}" + "".join(f"{'r' + str(r):>8}" for r in marks))
for label, d in runs.items():
    print(f"{label:<10}" + "".join(f"{d['acc'][r - 1]:>8.2f}" for r in marks if r <= len(d['acc'])))

print(f"\n{'Algorithm':<10}{'Final acc':>10}{'Best acc':>10}{'Best round':>11}{'Avg last 5':>11}{'Final loss':>11}{'Min loss':>10}{'Min-loss rd':>12}")
rows = []
for label, d in runs.items():
    best = max(d["acc"])
    row = [label, round(d["acc"][-1], 2), round(best, 2), d["rounds"][d["acc"].index(best)],
           round(sum(d["acc"][-5:]) / len(d["acc"][-5:]), 2), round(d["loss"][-1], 4),
           round(min(d["loss"]), 4), d["rounds"][d["loss"].index(min(d["loss"]))]]
    rows.append(row)
    print(f"{row[0]:<10}{row[1]:>10}{row[2]:>10}{row[3]:>11}{row[4]:>11}{row[5]:>11}{row[6]:>10}{row[7]:>12}")
print("Note: 'Best acc' is picked on the test set, so it is optimistic. Report the final-round and average-of-last-5 numbers.")

res = ART / f"results_r{R}.json"
if res.exists():
    b = json.loads(res.read_text())
    print(f"\nFinal metrics on the pooled test set ({sum(b['test_sizes'])} patients)")
    print(f"{'Model':<14}{'Acc':>8}{'Prec':>8}{'Recall':>8}{'F1':>8}{'AUC':>8}")
    for name, r in [("Local-only", b["local"]), ("Centralized", b["centralized"])] + [(k, v) for k, v in b["federated"].items()]:
        print(f"{name:<14}{r['accuracy']:>8}{r['precision']:>8}{r['recall']:>8}{r['f1']:>8}{r['roc_auc']:>8}")

with open(ART / f"comparison_r{R}.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["round"] + [f"{l}_acc" for l in runs] + [f"{l}_loss" for l in runs])
    for i in range(max(len(d["rounds"]) for d in runs.values())):
        w.writerow([i + 1] + [round(d["acc"][i], 2) if i < len(d["acc"]) else "" for d in runs.values()]
                   + [round(d["loss"][i], 4) if i < len(d["loss"]) else "" for d in runs.values()])

fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
for label, d in runs.items():
    ax[0].plot(d["rounds"], d["acc"], color=COLORS[label], marker="o", markersize=3, label=label)
    ax[1].plot(d["rounds"], d["loss"], color=COLORS[label], marker="o", markersize=3, label=label)
ax[0].set(title=f"Test accuracy per round ({R} rounds)", xlabel="Round", ylabel="Accuracy (%)")
ax[1].set(title=f"Test loss per round ({R} rounds)", xlabel="Round", ylabel="Loss")
for a in ax:
    a.grid(alpha=0.3)
    a.legend()
plt.tight_layout()
plt.savefig(ART / f"comparison_r{R}.png", dpi=150)
print(f"\nSaved {ART / f'comparison_r{R}.png'} and comparison_r{R}.csv")
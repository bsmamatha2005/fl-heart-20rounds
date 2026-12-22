"""Centralized and local-only baselines, plus full metrics of the saved federated models.

Usage:  python scripts\\baselines.py --rounds 20
Writes: artifacts\\results_r20.json  (read by compare.py)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fl_heart.data import HOSPITALS, artifact_dir, load_hospital
from fl_heart.task import Net, train

ap = argparse.ArgumentParser()
ap.add_argument("--rounds", type=int, default=20, help="rounds of the federated runs to evaluate")
ap.add_argument("--local-epochs", type=int, default=3)
ap.add_argument("--epochs", type=int, default=None, help="epochs for baselines (default: rounds x local-epochs)")
ap.add_argument("--seed", type=int, default=42)
args = ap.parse_args()
epochs = args.epochs or args.rounds * args.local_epochs


def probs(model, X):
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(torch.from_numpy(X))).numpy()


def scores(y, p):
    pred = (p >= 0.5).astype(int)
    r = lambda v: round(float(v) * 100, 2)
    return {"accuracy": r(accuracy_score(y, pred)), "precision": r(precision_score(y, pred, zero_division=0)),
            "recall": r(recall_score(y, pred)), "f1": r(f1_score(y, pred)), "roc_auc": r(roc_auc_score(y, p))}


def fit(X, y, n_epochs):
    torch.manual_seed(args.seed)
    model = Net()
    loader = DataLoader(TensorDataset(torch.from_numpy(X), torch.from_numpy(y)), batch_size=32, shuffle=True)
    train(model, loader, n_epochs, 0.01, "cpu")
    return model


def evaluate(models, tests):
    """models: one model per hospital (or the same model repeated). Returns pooled + per-hospital scores."""
    P = [probs(m, X) for m, (X, _) in zip(models, tests)]
    Y = [y for _, y in tests]
    out = scores(np.concatenate(Y), np.concatenate(P))
    out["per_hospital"] = [round(float(accuracy_score(y, (p >= 0.5).astype(int))) * 100, 2) for p, y in zip(P, Y)]
    return out


data = [load_hospital(i) for i in range(len(HOSPITALS))]
tests = [(d[1], d[3]) for d in data]
results = {"rounds": args.rounds, "baseline_epochs": epochs, "hospitals": HOSPITALS,
           "test_sizes": [len(t[1]) for t in tests], "federated": {}}

print(f"Centralized baseline ({epochs} epochs on pooled training data)...")
central = fit(np.concatenate([d[0] for d in data]), np.concatenate([d[2] for d in data]), epochs)
results["centralized"] = evaluate([central] * 4, tests)

print(f"Local-only baselines ({epochs} epochs per hospital)...")
local_models = [fit(d[0], d[2], epochs) for d in data]
results["local"] = evaluate(local_models, tests)

for algo in ("fedavg", "fedprox", "fedcurv"):
    path = artifact_dir() / f"{algo}_r{args.rounds}_model.pt"
    if not path.exists():
        print(f"  (skipping {algo}: {path.name} not found)")
        continue
    net = Net()
    net.load_state_dict(torch.load(path, map_location="cpu"))
    results["federated"][algo] = evaluate([net] * 4, tests)

out = artifact_dir() / f"results_r{args.rounds}.json"
out.write_text(json.dumps(results, indent=2))

print(f"\nPooled test set: {sum(results['test_sizes'])} patients {dict(zip(HOSPITALS, results['test_sizes']))}")
print(f"{'model':<14}{'acc':>8}{'prec':>8}{'recall':>8}{'F1':>8}{'AUC':>8}")
rows = [("Local-only", results["local"]), ("Centralized", results["centralized"])] + \
       [(k, v) for k, v in results["federated"].items()]
for name, r in rows:
    print(f"{name:<14}{r['accuracy']:>8}{r['precision']:>8}{r['recall']:>8}{r['f1']:>8}{r['roc_auc']:>8}")
print("\nSaved", out)
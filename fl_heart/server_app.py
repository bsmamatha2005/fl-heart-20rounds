"""Flower ServerApp: picks the strategy, runs N rounds, saves model + per-round history."""
import json

import torch
from flwr.app import ArrayRecord, ConfigRecord, Context
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import FedAvg, FedProx

from .data import artifact_dir
from .fedcurv import FedCurv
from .task import Net

app = ServerApp()


@app.main()
def main(grid: Grid, context: Context) -> None:
    rounds = int(context.run_config["num-server-rounds"])
    lr = context.run_config["learning-rate"]
    mu = float(context.run_config["proximal-mu"])
    lam = float(context.run_config["curv-lambda"])
    seed = int(context.run_config["seed"])

    if mu > 0 and lam > 0:
        raise ValueError("Set only one of proximal-mu (FedProx) or curv-lambda (FedCurv).")
    if lam > 0:
        name, strategy = "fedcurv", FedCurv(curv_lambda=lam, fraction_evaluate=1.0)
    elif mu > 0:
        name, strategy = "fedprox", FedProx(fraction_evaluate=1.0, proximal_mu=mu)
    else:
        name, strategy = "fedavg", FedAvg(fraction_evaluate=1.0)

    torch.manual_seed(seed)                       # same starting model every run
    result = strategy.start(
        grid=grid,
        initial_arrays=ArrayRecord(Net().state_dict()),
        train_config=ConfigRecord({"lr": lr}),
        num_rounds=rounds,
    )

    out = artifact_dir()
    tag = f"{name}_r{rounds}"                     # e.g. fedavg_r20: runs never overwrite each other
    torch.save(result.arrays.to_torch_state_dict(), out / f"{tag}_model.pt")

    history = {"algorithm": name, "rounds": rounds, "mu": mu, "curv_lambda": lam, "seed": seed}
    for key in ("train_metrics_clientapp", "evaluate_metrics_clientapp"):
        data = getattr(result, key, None)
        if data:
            history[key] = {str(r): dict(m) for r, m in data.items()}
    (out / f"{tag}_history.json").write_text(json.dumps(history, indent=2))
    print(f"Saved {out / (tag + '_model.pt')} and {tag}_history.json")
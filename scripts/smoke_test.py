"""Quick test (about 1 minute) of the model, FedCurv maths and a 2-round FedCurv loop.
Run it before the long experiments:  python scripts\\smoke_test.py
"""
import sys
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from flwr.app import ArrayRecord, ConfigRecord, Context, RecordDict
from flwr.supercore.task_identity import TaskIdentity

TaskIdentity.run_id = 1
TaskIdentity.task_id = 1
TaskIdentity.node_id = 0

import flwr.serverapp.strategy.fedavg as fa
from fl_heart.client_app import evaluate as client_eval
from fl_heart.client_app import train as client_train
from fl_heart.fedcurv import FedCurv, pack, unpack
from fl_heart.task import Net, fisher_diag, flat_params, load_data, train

print("1) model, Fisher and FedCurv penalty on Cleveland")
torch.manual_seed(0)
model = Net()
tr, _ = load_data(0, 32)
print("   normal loss:", round(train(model, tr, 1, 0.01, "cpu"), 4))
F = fisher_diag(model, tr, "cpu")
A, b = unpack(pack(F, F * flat_params(model)))
print("   Fisher/weights size:", F.shape, "| pack-unpack OK:", A.shape == b.shape == F.shape)
print("   FedCurv loss:", round(train(model, tr, 1, 0.01, "cpu", 0.0, (A, b), 1.0), 4))

print("2) two FedCurv rounds with the real strategy and the real client code")
NODES = [101, 102, 103, 104]
RUN_CONFIG = {"batch-size": 32, "local-epochs": 3, "seed": 42}


class FakeGrid:
    def get_node_ids(self):
        return NODES


def ctx(nid):
    return Context(run_id=1, node_id=nid, node_config={"partition-id": NODES.index(nid), "num-partitions": 4},
                   state=RecordDict(), run_config=RUN_CONFIG)


strategy = FedCurv(curv_lambda=1.0, fraction_evaluate=1.0)
arrays = ArrayRecord(Net().state_dict())
with mock.patch.object(fa, "sample_nodes", lambda g, m, s: (NODES, NODES)):
    for rnd in (1, 2):
        msgs = list(strategy.configure_train(rnd, arrays, ConfigRecord({"lr": 0.01}), FakeGrid()))
        replies = [client_train(m, ctx(m.metadata.dst_node_id)) for m in msgs]
        arrays, _ = strategy.aggregate_train(rnd, replies)
        em = list(strategy.configure_evaluate(rnd, arrays, ConfigRecord({}), FakeGrid()))
        ev = [client_eval(m, ctx(m.metadata.dst_node_id)) for m in em]
        metrics = strategy.aggregate_evaluate(rnd, ev)
        print(f"   round {rnd}: eval_acc = {metrics['eval_acc']:.4f}")
print("\nSMOKE TEST OK")
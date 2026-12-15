"""Mask whole feature groups by exposing only the declared input columns."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .data import COLUMNS

F, B = tuple(range(6)), tuple(range(6, 12))
FT, BT = tuple(range(12, 17)), tuple(range(17, 22))


@dataclass(frozen=True)
class Task:
    inputs: tuple[int, ...]
    targets: tuple[int, ...]

    def describe(self):
        return {"inputs": [COLUMNS[i] for i in self.inputs],
                "targets": [COLUMNS[i] for i in self.targets]}


TASKS = {
    "T1": Task(FT, BT),
    "T2": Task(F + B, FT + BT),
    "T3": Task(FT + BT, F + B),
    "T4": Task(F + FT, B + BT),
}


def network(n_in: int, n_out: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(n_in, 64), nn.ReLU(), nn.Linear(64, 4), nn.ReLU(),
                         nn.Linear(4, 64), nn.ReLU(), nn.Linear(64, n_out))


def make_batch(x: np.ndarray, task: Task):
    inputs, targets = x[:, task.inputs], x[:, task.targets]
    good = np.isfinite(inputs).any(1) & np.isfinite(targets).any(1)
    # Mean imputation in standardised space, without exposing packet counts as
    # extra input features. Missing target coordinates must stay masked.
    inputs = np.nan_to_num(inputs[good], nan=0.0)
    return good, torch.from_numpy(inputs), torch.from_numpy(targets[good])


def row_errors(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    valid = torch.isfinite(target)
    delta = torch.where(valid, pred - torch.nan_to_num(target), 0.0)
    return delta.square().sum(1) / valid.sum(1)


def fit(x, task, args, device):
    good, inputs, targets = make_batch(x, task)
    if not len(inputs) or not torch.isfinite(targets).any(0).all():
        raise ValueError("No valid normal training data for one or more prediction targets.")
    torch.manual_seed(args.seed)
    net = network(inputs.shape[1], targets.shape[1]).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
    # One copy on the A100 instead of per-row CPU DataLoader dispatch.
    inputs, targets = inputs.to(device), targets.to(device)
    rng = torch.Generator().manual_seed(args.seed)
    history = []
    for epoch in range(args.epochs):
        order = torch.randperm(len(inputs), generator=rng).to(device)
        total = torch.zeros((), device=device, dtype=torch.float64)
        for ix in order.split(args.batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = row_errors(net(inputs[ix]), targets[ix]).mean()
            loss.backward()
            optimizer.step()
            total += loss.detach() * len(ix)
        current = total.item() / len(inputs)
        if not np.isfinite(current):
            raise ValueError("Non-finite training loss.")
        history.append(current)
        print(f"  epoch {epoch + 1}/{args.epochs}  masked MSE={current:.7g}", flush=True)
    return net.eval(), {"rows_used": int(good.sum()), "loss": history}


@torch.inference_mode()
def predict(net, x, task, batch_size, device):
    good, inputs, targets = make_batch(x, task)
    scores = np.full(len(x), np.nan, dtype=np.float32)
    if good.any():
        chunks = []
        for start in range(0, len(inputs), batch_size):
            block = slice(start, start + batch_size)
            pred = net(inputs[block].to(device))
            chunks.append(row_errors(pred, targets[block].to(device)))
        scores[good] = torch.cat(chunks).cpu().numpy()
        if not np.isfinite(scores[good]).all():
            raise ValueError("Non-finite model scores.")
    return scores

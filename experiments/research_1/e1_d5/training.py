"""Reuse E1 C4 losses and the E1-D4 S2 random sampler with a variable draw budget."""
import copy

import numpy as np
import torch

from ..e1 import training as t
from ..e1.metrics import classification
from ..e1.storage import table
from ..e1_d2.diagnostics import BOT, NORMAL
from ..e1_d4.run import schedule

ARMS = tuple(f"A{i}" for i in range(7))


def make_plan(train, arm):
    plan = schedule(train)
    base = len(plan.short_ids)
    if arm not in ARMS or plan.count <= 6 * base:
        raise ValueError("Expected A0-A6 and the DoS/42 sampling range")
    if arm != "A6":
        plan.extra = ARMS.index(arm) * base
    return plan


def draw(plan, arm, epoch):
    ids = plan.order("S0" if arm == "A0" else "S2", epoch)
    audit = plan.audit(ids)
    if (len(ids) != plan.n or audit["short_bot_draws"] != len(plan.short_ids)+plan.extra
            or audit["bot_draws"] != len(plan.bot_ids)+plan.extra):
        raise RuntimeError(f"Sampling budget mismatch: {arm}")
    return ids, audit


def fit(path, arm, plan, model, data, labels, weights):
    x, val = data["train"]["X"], data["validation"]
    yv = val["y"]
    target = val["masks"]["short"] & (yv == BOT)
    optimizer = torch.optim.Adam(model.parameters(), lr=t.LR, weight_decay=t.DECAY)
    best, history = None, []
    for epoch in range(1, t.EPOCHS+1):
        model.train()
        ids, audit = draw(plan, arm, epoch)
        batches = list(torch.as_tensor(ids, device=x.device).split(t.BATCH))
        if len(batches[-1]) == 1:
            batches[-2:] = [torch.cat(batches[-2:])]
        sums = torch.zeros(3, device=x.device, dtype=torch.float64)
        for idx in batches:
            optimizer.zero_grad(set_to_none=True)
            loss, ce, sup = t.batch_loss(model, x[idx], labels[idx], weights, True)
            loss.backward()
            optimizer.step()
            sums += torch.stack((loss.detach(), ce, sup)) * len(idx)
        total, ce, sup = (sums / len(x)).tolist()
        if not np.isfinite(total):
            raise FloatingPointError(f"{arm} epoch {epoch}: invalid training loss")
        pred = t.infer(model, val["X"], embeddings=False)["pred"]
        metrics = classification(yv, pred)
        score = metrics["macro_f1"]
        hit = int((pred[target] == BOT).sum())
        fp = int(((yv == NORMAL) & (pred == BOT)).sum())
        history.append(dict(epoch=epoch, loss=total, ce=ce, supcon=sup, **audit, **metrics,
                            short_hits=hit, normal_to_bot=fp))
        print(f"{arm} epoch={epoch} macro_f1={score:.6f} short Bot={hit}/{target.sum()} "
              f"Normal->Bot={fp}", flush=True)
        if best is None or score > best["macro_f1"]:
            best = dict(epoch=epoch, macro_f1=score)
            state = copy.deepcopy(model.state_dict())
        if epoch - best["epoch"] >= t.PATIENCE:
            break
    model.load_state_dict(state)
    torch.save(state, path/"best.pt")
    table(path/"history.csv", history)
    return best

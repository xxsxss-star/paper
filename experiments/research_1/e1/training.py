"""Paired 2x2 loss comparison, with two dropout views in every arm."""
import copy

import numpy as np
import torch
from torch.nn import functional as F

from ..legacy.C2.weights import class_balanced_weights
from ..legacy.C3.losses import supervised_contrastive_loss
from ..legacy.common.model import BaselineMLP
from .metrics import N, classification

ARMS = {"C1": (False, False), "C2": (True, False),
        "C3": (False, True), "C4": (True, True)}
SEED = 42
BATCH = 512
EPOCHS = 20
PATIENCE = 3
LR = .001
DECAY = .0001
BETA = .9999
TEMP = .07
ALPHA = .1


@torch.inference_mode()
def infer(model, x, embeddings=True):
    model.eval()
    pred, features = [], []
    for batch in x.split(8192):
        logits, z = model(batch)
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Nonfinite classifier output")
        pred.append(logits.argmax(1).cpu().numpy().astype(np.int8))
        if embeddings:
            features.append(F.normalize(z, dim=1).cpu().numpy())
    result = dict(pred=np.concatenate(pred))
    if embeddings:
        result["z"] = np.concatenate(features)
        if not np.allclose(np.linalg.norm(result["z"], axis=1), 1, atol=1e-5):
            raise FloatingPointError("Invalid normalized embeddings")
    return result


def batch_loss(model, x, y, weights, contrast):
    logits_a, a = model(x)
    logits_b, b = model(x)
    ce = .5 * (F.cross_entropy(logits_a, y, weight=weights) +
               F.cross_entropy(logits_b, y, weight=weights))
    sup = supervised_contrastive_loss(torch.stack([a, b], 1), y, temperature=TEMP) \
        if contrast else ce.new_zeros(())
    return ce + ALPHA * sup, ce.detach(), sup.detach()


def train(arm, x, y, xv, yv):
    torch.manual_seed(SEED)
    rng = torch.Generator().manual_seed(SEED)
    model = BaselineMLP(68, N).to(x.device)
    balanced, contrast = ARMS[arm]
    counts = np.bincount(y, minlength=N)
    weights = class_balanced_weights(counts, beta=BETA) if balanced else np.ones(N)
    w = torch.as_tensor(weights, dtype=torch.float32, device=x.device)
    labels = torch.as_tensor(y, dtype=torch.long, device=x.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=DECAY)
    best, history = None, []
    for epoch in range(1, EPOCHS+1):
        model.train()
        order = torch.randperm(len(x), generator=rng).to(x.device)
        batches = list(order.split(BATCH))
        if len(batches[-1]) == 1:  # BatchNorm needs at least two rows.
            batches[-2:] = [torch.cat(batches[-2:])]
        sums = torch.zeros(3, device=x.device, dtype=torch.float64)
        for ids in batches:
            optimizer.zero_grad(set_to_none=True)
            loss, ce, sup = batch_loss(model, x[ids], labels[ids], w, contrast)
            loss.backward()
            optimizer.step()
            sums += torch.stack((loss.detach(), ce, sup)) * len(ids)
        total, ce, sup = (sums / len(x)).tolist()
        if not np.isfinite(total):
            raise FloatingPointError(f"{arm} epoch {epoch}: invalid training loss")
        metrics = classification(yv, infer(model, xv, embeddings=False)["pred"])
        history.append(dict(epoch=epoch, loss=total, ce=ce, supcon=sup, **metrics))
        score = metrics["macro_f1"]
        print(f"{arm} epoch {epoch:02d} loss={total:.5f} val_macro_f1={score:.6f}", flush=True)
        if best is None or score > best["macro_f1"]:
            best = dict(epoch=epoch, macro_f1=score)
            state = copy.deepcopy(model.state_dict())
        if epoch - best["epoch"] >= PATIENCE:
            break
    model.load_state_dict(state)
    return model, history, dict(**best, counts=counts.tolist(), weights=weights.tolist())

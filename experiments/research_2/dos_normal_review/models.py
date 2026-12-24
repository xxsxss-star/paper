"""Fit the legacy DAE recipe, Zhou candidates, and fixed groups on this fold."""

from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn

from ..zhou_five_groups.compare_availability import AVAILABILITY_METHOD, IAT_GROUPS, fusion_margins
from ..zhou_five_groups.run import FEATURE_GROUPS, METHOD
from ..zhou_reproduction.features import BASELINE_COLUMNS
from ..zhou_reproduction.model import reconstruction_errors, train_autoencoder
from ..zhou_reproduction.run import BASELINE, GROUPED, feature_groups
from ..zhou_reproduction.scoring import OperatingPoint, abnormal_score, fuse, select_candidates, validation_point


DAE = "normal_dae"


def train_dae(train, validation, device, seed, epochs):
    # Original R2D0 Normal model, with V1 as its early-stopping data.
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(78, 64), nn.ReLU(), nn.Linear(64, 32),
                          nn.ReLU(), nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 78)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.00001)
    rng = torch.Generator(device=device).manual_seed(seed)
    data = torch.from_numpy(np.ascontiguousarray(train)).to(device)
    batch_size = 1024
    best, state, stale = float("inf"), None, 0
    history = []
    for epoch in range(epochs):
        model.train()
        total = torch.zeros((), dtype=torch.float64, device=device)
        for batch, indices in enumerate(torch.randperm(len(data), generator=rng, device=device).split(batch_size)):
            clean = data[indices]
            mask_rng = torch.Generator(device=device).manual_seed(seed + epoch * 1_000_003 + batch)
            mask = torch.rand(clean.shape, device=device, generator=mask_rng) < 0.10
            error = nn.functional.mse_loss(model(clean.masked_fill(mask, 0)), clean)
            optimizer.zero_grad(set_to_none=True)
            error.backward()
            optimizer.step()
            total += error.detach().double() * len(clean)
        model.eval()
        mse = reconstruction_errors(model, validation, list(range(78)), device, batch_size).mean().item()
        history.append({"epoch": epoch + 1, "validation_mse": mse, "train_mse": total.item() / len(data)})
        print(f"Normal DAE epoch {epoch + 1:>2}/{epochs} V1 MSE {mse:.8g}", flush=True)
        if mse < best - 1e-12:
            best = mse
            state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= 4:
                break
    model.load_state_dict(state)
    return model.eval(), history


@dataclass
class Group:
    model: nn.Module
    columns: list[int]
    point: OperatingPoint
    reference: np.ndarray

    def score(self, matrix, device, batch_size):
        errors = reconstruction_errors(self.model, matrix, self.columns, device, batch_size)
        return abnormal_score(errors, self.reference, self.point.threshold)


def train_grouped(train, v1, v1_attack, device, epochs, batch_size, seed):
    candidates, _, _ = feature_groups(v1)
    # Include the plain AE as an inexpensive additional reference for grouping.
    names = dict(candidates)
    names.update(FEATURE_GROUPS)
    column_index = {name: i for i, name in enumerate(BASELINE_COLUMNS)}
    groups, details = {}, {}
    for name, features in names.items():
        columns = [column_index[f] for f in features]
        print(f"Training {name} ({len(columns)} features)", flush=True)
        model, losses = train_autoencoder(train[:, columns], device, epochs, batch_size, 0.001, seed)
        errors = reconstruction_errors(model, v1, columns, device, batch_size)
        point = validation_point(v1_attack, errors)
        reference = (np.empty(0) if name == BASELINE else
                     np.sort(reconstruction_errors(model, train, columns, device, batch_size)))
        groups[name] = Group(model, columns, point, reference)
        details[name] = {"features": list(features), "v1": asdict(point), "train_mse": losses}
    zhou_selected, zhou_weights = select_candidates(
        candidates, {name: groups[name].point for name in candidates}, 1,
    )
    auc_total = sum(groups[name].point.auc for name in FEATURE_GROUPS)
    if auc_total <= 0:
        raise ValueError("The fixed groups have no positive V1 AUC mass.")
    fixed_weights = {name: groups[name].point.auc / auc_total for name in FEATURE_GROUPS}
    return groups, zhou_selected, zhou_weights, fixed_weights, details


def score_methods(groups, selected, zhou_weights, fixed_weights, dae, matrix, matrix78,
                  patterns, device, batch_size):
    zhou_scores = {name: groups[name].score(matrix, device, batch_size) for name in selected}
    normal, abnormal = fuse(zhou_scores, zhou_weights)
    baseline = groups[BASELINE]
    scores = {
        DAE: reconstruction_errors(dae, matrix78, list(range(78)), device, 1024),
        BASELINE: reconstruction_errors(baseline.model, matrix, baseline.columns, device, batch_size),
        GROUPED: abnormal - normal,
    }
    fixed_scores = {name: groups[name].score(matrix, device, batch_size) for name in FEATURE_GROUPS}
    scores.update(fusion_margins(fixed_scores, fixed_weights, patterns))
    both = patterns[IAT_GROUPS]
    np.testing.assert_array_equal(scores[METHOD][both], scores[AVAILABILITY_METHOD][both])
    return scores

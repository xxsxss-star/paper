"""Normal-only flow fusion of five group-level anomaly scores."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import torch
from torch import nn

_GROUP_COUNT = 5
_FIRST_SPLIT = 2
COUPLING_BLOCKS = 2
MEMBER_TRAIN_FRACTION = 0.8
_MAX_LOG_SCALE = 2.0


def _score_matrix(scores: np.ndarray) -> np.ndarray:
    matrix = np.asarray(scores, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] != _GROUP_COUNT:
        raise ValueError(f"Expected scores with shape (n, {_GROUP_COUNT}), got {matrix.shape}")
    if not np.isfinite(matrix).all():
        raise ValueError("Group scores must be finite")
    return matrix


class _AffineCoupling(nn.Module):
    def __init__(self, fixed_features: int, updated_features: int) -> None:
        super().__init__()
        self.conditioner = nn.Sequential(
            nn.Linear(fixed_features, 32),
            nn.SiLU(),
            nn.Linear(32, 2 * updated_features),
        )
        nn.init.zeros_(self.conditioner[-1].weight)
        nn.init.zeros_(self.conditioner[-1].bias)

    def forward(self, fixed: torch.Tensor, updated: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        raw_scale, shift = self.conditioner(fixed).chunk(2, dim=1)
        log_scale = _MAX_LOG_SCALE * raw_scale.tanh()
        return updated * log_scale.exp() + shift, log_scale.sum(dim=1)


class _CouplingBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        second_split = _GROUP_COUNT - _FIRST_SPLIT
        self.update_right = _AffineCoupling(_FIRST_SPLIT, second_split)
        self.update_left = _AffineCoupling(second_split, _FIRST_SPLIT)

    def forward(self, left: torch.Tensor, right: torch.Tensor) -> tuple[torch.Tensor, ...]:
        right, right_logdet = self.update_right(left, right)
        left, left_logdet = self.update_left(right, left)
        return left, right, right_logdet + left_logdet


class _Flow(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(_CouplingBlock() for _ in range(COUPLING_BLOCKS))

    def nll(self, scores: torch.Tensor) -> torch.Tensor:
        left, right = scores[:, :_FIRST_SPLIT], scores[:, _FIRST_SPLIT:]
        logdet = scores.new_zeros(len(scores))
        for block in self.blocks:
            left, right, block_logdet = block(left, right)
            logdet = logdet + block_logdet
        squared_norm = left.square().sum(dim=1) + right.square().sum(dim=1)
        gaussian_nll = 0.5 * (squared_norm + _GROUP_COUNT * math.log(2 * math.pi))
        return gaussian_nll - logdet


def _standardize(
    scores: np.ndarray, mean: np.ndarray, scale: np.ndarray, device: torch.device
) -> torch.Tensor:
    standardized = torch.from_numpy((scores - mean) / scale).to(dtype=torch.float32)
    if not torch.isfinite(standardized).all():
        raise ValueError("Standardized group scores must be finite in float32")
    return standardized.to(device)


@torch.inference_mode()
def _batch_nll(
    model: _Flow,
    scores: np.ndarray,
    mean: np.ndarray,
    scale: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    result = np.empty(len(scores), dtype=np.float32)
    for start in range(0, len(scores), batch_size):
        end = start + batch_size
        batch = _standardize(scores[start:end], mean, scale, device)
        result[start:end] = model.nll(batch).cpu().numpy()
    if not np.isfinite(result).all():
        raise FloatingPointError("Flow produced a nonfinite negative log likelihood")
    return result


@dataclass
class _FlowMember:
    model: _Flow
    sorted_train_nll: np.ndarray


@dataclass
class FittedFlowFuse:
    mean: np.ndarray
    scale: np.ndarray
    members: list[_FlowMember]
    device: torch.device

    def score(self, scores: np.ndarray, *, batch_size: int) -> np.ndarray:
        """Average the fraction of benign reference NLLs strictly below each NLL."""
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        matrix = _score_matrix(scores)
        ranks = np.zeros(len(matrix), dtype=np.float64)
        for member in self.members:
            nll = _batch_nll(member.model, matrix, self.mean, self.scale, self.device, batch_size)
            reference = member.sorted_train_nll
            ranks += np.searchsorted(reference, nll, side="left") / len(reference)
        return ranks / len(self.members)

    def checkpoint(self) -> dict:
        """Return a device-independent snapshot of the fitted fusion model."""
        return {
            "version": 1,
            "mean": torch.from_numpy(self.mean.copy()),
            "scale": torch.from_numpy(self.scale.copy()),
            "members": [
                {
                    "state_dict": {
                        key: value.detach().cpu().clone()
                        for key, value in member.model.state_dict().items()
                    },
                    "sorted_train_nll": torch.from_numpy(member.sorted_train_nll.copy()),
                }
                for member in self.members
            ],
        }


def fit_flowfuse(
    train_scores: np.ndarray,
    *,
    device: torch.device,
    seed: int,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    ensemble_size: int = 4,
) -> FittedFlowFuse:
    """Fit the score standardizer, flow ensemble, and rank references on benign rows."""
    matrix = _score_matrix(train_scores)
    if len(matrix) == 0:
        raise ValueError("At least one benign training row is required")
    if epochs < 1 or batch_size < 1 or ensemble_size < 1:
        raise ValueError("epochs, batch_size, and ensemble_size must be positive")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive")
    mean = matrix.mean(axis=0)
    scale = matrix.std(axis=0)
    if not np.isfinite(mean).all() or not np.isfinite(scale).all():
        raise ValueError("Benign training score statistics must be finite")
    scale[(scale == 0) | (np.ptp(matrix, axis=0) == 0)] = 1.0
    device = torch.device(device)
    standardized = _standardize(matrix, mean, scale, device)
    subset_size = max(1, int(len(matrix) * MEMBER_TRAIN_FRACTION))
    members = []
    for index, member_seed in enumerate(np.random.SeedSequence(seed).spawn(ensemble_size), 1):
        rng = np.random.default_rng(member_seed)
        subset = rng.choice(len(matrix), size=subset_size, replace=False)
        print(f"Fitting coupling flow {index}/{ensemble_size} on {subset_size:,} benign rows.", flush=True)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(int(rng.integers(2**63)))
            model = _Flow()
        model = model.to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        for _ in range(epochs):
            shuffled = torch.from_numpy(rng.permutation(subset)).to(device)
            for indices in shuffled.split(batch_size):
                batch = standardized[indices]
                optimizer.zero_grad(set_to_none=True)
                loss = model.nll(batch).mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError("Flow training produced a nonfinite loss")
                loss.backward()
                optimizer.step()
        model.eval()
        train_nll = _batch_nll(model, matrix, mean, scale, device, batch_size)
        members.append(_FlowMember(model=model, sorted_train_nll=np.sort(train_nll)))
    return FittedFlowFuse(mean=mean, scale=scale, members=members, device=device)

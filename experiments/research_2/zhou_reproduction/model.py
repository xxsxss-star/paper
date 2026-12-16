"""Fully connected autoencoder with the hidden widths reported for Table 2."""

import numpy as np
import torch
from torch import nn


HIDDEN_WIDTHS = (32, 18, 32)


def make_autoencoder(width: int) -> nn.Sequential:
    # Table 2 gives 64 -> 32 -> 18 -> 32 -> 64. Group widths vary, so match
    # the end layers to the actual feature count and keep the three hidden layers.
    widths = (width, *HIDDEN_WIDTHS, width)
    layers = []
    for position, (inputs, outputs) in enumerate(zip(widths, widths[1:])):
        layers.append(nn.Linear(inputs, outputs))
        if position < len(widths) - 2:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


def train_autoencoder(values: np.ndarray, device: torch.device, epochs: int,
                      batch_size: int, learning_rate: float, seed: int):
    torch.manual_seed(seed)
    model = make_autoencoder(values.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    # The largest normal training matrix is ~113 MiB, practical to keep on A100.
    data = torch.from_numpy(np.ascontiguousarray(values)).to(device)
    rng = torch.Generator(device=device).manual_seed(seed)
    losses = []
    for epoch in range(epochs):
        order = torch.randperm(len(data), generator=rng, device=device)
        total = torch.zeros((), device=device, dtype=torch.float64)
        for indices in order.split(batch_size):
            batch = data[indices]
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(model(batch), batch)
            loss.backward()
            optimizer.step()
            total += loss.detach().double() * len(indices)
        measured = total.item() / len(data)
        if not np.isfinite(measured):
            raise ValueError(f"Invalid AE training loss at epoch {epoch + 1}.")
        losses.append(measured)
        print(f"  epoch {epoch + 1:>2}/{epochs} normal MSE {measured:.8g}", flush=True)
    return model.eval(), losses


@torch.inference_mode()
def reconstruction_errors(model: nn.Module, matrix: np.ndarray, columns: list[int],
                          device: torch.device, batch_size: int) -> np.ndarray:
    # Keep scores in float64 so ROC cutoffs between adjacent float32 errors
    # are compared without rounding the cutoff back to a score.
    output = np.empty(len(matrix), dtype=np.float64)
    for start in range(0, len(matrix), batch_size):
        block = slice(start, start + batch_size)
        batch = torch.from_numpy(np.ascontiguousarray(matrix[block, columns])).to(device)
        output[block] = (model(batch) - batch).square().mean(1).cpu().numpy()
    if not np.isfinite(output).all():
        raise ValueError("Invalid reconstruction error.")
    return output

"""Load and transform the frozen Gate 1 data artifacts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np


def load_preprocessor(path: Path) -> dict[str, Any]:
    """Load the training-only preprocessor created by the CPU Gate 1 run."""
    fitted = joblib.load(path)
    if not isinstance(fitted, dict) or not {"imputer", "scaler"} <= set(fitted):
        raise ValueError("invalid frozen Gate 1 preprocessor")
    return fitted


def transform_with_preprocessor(
    fitted: dict[str, Any], values: np.ndarray
) -> np.ndarray:
    """Apply frozen imputation and scaling without refitting."""
    clean = np.asarray(values, dtype=np.float64).copy()
    clean[~np.isfinite(clean)] = np.nan
    imputed = fitted["imputer"].transform(clean)
    return fitted["scaler"].transform(imputed).astype(np.float32)


def load_cache(path: Path) -> dict[str, np.ndarray]:
    """Load the immutable formal DoS x 42 cache."""
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def load_selected_cache(
    path: Path, names: list[str] | tuple[str, ...]
) -> dict[str, np.ndarray]:
    """Load only named arrays, avoiding large unused sample-id arrays."""
    with np.load(path, allow_pickle=False) as archive:
        missing = sorted(set(names) - set(archive.files))
        if missing:
            raise ValueError(f"cache arrays missing: {missing}")
        return {name: archive[name] for name in names}

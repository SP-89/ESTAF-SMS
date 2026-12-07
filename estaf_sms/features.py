"""Feature selection and training-only augmentation (Section III-A).

Channel-frequency features are ranked by univariate regression F
statistics fitted strictly within each training partition. Retaining D
features yields an (n_windows, D) sequence per participant.

Training augmentation applies time warping, Gaussian noise injection and
sequence shifting, each with probability 0.5 (warp/noise scale 0.05,
maximum shift of one sequence position, edge-value padding). Validation
and test sequences are never augmented.
"""

from __future__ import annotations

import numpy as np
from sklearn.feature_selection import SelectKBest, f_regression


class FeatureSelector:
    """SelectKBest(f_regression) wrapper fitted on training windows only."""

    def __init__(self, n_features: int = 30):
        self.n_features = n_features
        self._sel: SelectKBest | None = None

    def fit(self, log_psd_list: list[np.ndarray], y: np.ndarray):
        # log_psd_list: per-participant (N, C, F) tensors; one row per
        # window, target repeated across the participant's windows.
        X = np.concatenate([t.reshape(t.shape[0], -1) for t in log_psd_list])
        yy = np.concatenate([np.full(t.shape[0], v) for t, v in zip(log_psd_list, y)])
        self._sel = SelectKBest(f_regression, k=self.n_features).fit(X, yy)
        return self

    def transform(self, log_psd: np.ndarray) -> np.ndarray:
        flat = log_psd.reshape(log_psd.shape[0], -1)
        return self._sel.transform(flat)

    @property
    def selected_indices(self) -> np.ndarray:
        return self._sel.get_support(indices=True)


def time_warp(x: np.ndarray, rng: np.random.Generator, sigma: float = 0.05) -> np.ndarray:
    """Smooth random resampling of sequence positions (scale sigma)."""
    n = x.shape[0]
    t = np.arange(n, dtype=float)
    perturb = rng.normal(0.0, sigma * n, size=n)
    # smooth the perturbation to obtain a monotone-ish warp mapping
    kernel = np.ones(5) / 5.0
    perturb = np.convolve(perturb, kernel, mode="same")
    omega = np.clip(t + perturb, 0, n - 1)
    omega = np.sort(omega)
    idx = omega.astype(int)
    frac = (omega - idx)[:, None]
    hi = np.minimum(idx + 1, n - 1)
    return x[idx] * (1 - frac) + x[hi] * frac


def add_noise(x: np.ndarray, rng: np.random.Generator, sigma: float = 0.05) -> np.ndarray:
    return x + rng.normal(0.0, sigma, size=x.shape)


def shift_sequence(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Shift by one position with edge-value repetition."""
    delta = rng.choice([-1, 1])
    if delta == 1:
        return np.concatenate([x[:1], x[:-1]], axis=0)
    return np.concatenate([x[1:], x[-1:]], axis=0)


def augment(x: np.ndarray, rng: np.random.Generator, p: float = 0.5) -> np.ndarray:
    """Training-only augmentation; each operation applied with prob p."""
    if rng.random() < p:
        x = time_warp(x, rng)
    if rng.random() < p:
        x = add_noise(x, rng)
    if rng.random() < p:
        x = shift_sequence(x, rng)
    return x
"""Participant-wise nested cross-validation (Section IV-C).

Five outer test folds, three inner folds for configuration selection.
All windows of a participant stay in one fold. Feature selection, global
normalization and target standardization are fitted strictly within each
inner training partition. Configuration selection uses mean inner-fold
MAE in clinical-score units; early stopping monitors inner-validation
MAE (patience 10) subject to the selected epoch limit. The outer refit
uses the inner-selected best epoch count, fixed before refitting, and is
evaluated once on the held-out outer fold. Predictions are transformed
back to clinical units and clipped to the scale range.

Candidate grid (24 configurations): features {30, 300} x normalization
{global, participant} x epoch limit {16, 48} x learning rate
{0.001, 0.005, 0.01}. Optimizer: AdamW, weight decay 1e-3, batch size 32,
gradient-norm clipping at 1, MSE on standardized targets.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from .features import FeatureSelector, augment
from .model import ESTAFSMS
from .preprocessing import normalize_features

GRID = list(itertools.product([30, 300], ["global", "participant"],
                              [16, 48], [0.001, 0.005, 0.01]))


@dataclass
class Config:
    n_features: int = 30
    norm: str = "participant"
    max_epochs: int = 48
    lr: float = 0.001


@dataclass
class Dataset:
    """Per-participant log-PSD tensors and one label per participant."""
    tensors: list[np.ndarray]          # each (N, C, F)
    labels: np.ndarray                 # (n_participants,)
    scale_range: tuple = (0.0, 100.0)  # clinical scale bounds for clipping
    participant_ids: list = field(default_factory=list)


def make_folds(n: int, k: int, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    return [np.sort(f) for f in np.array_split(idx, k)]


def _prep(dataset: Dataset, train_idx: np.ndarray, eval_idx: np.ndarray,
          cfg: Config):
    """Fit selector/normalizer/target scaler on training participants only."""
    sel = FeatureSelector(cfg.n_features).fit(
        [dataset.tensors[i] for i in train_idx], dataset.labels[train_idx]
    )
    y_mean = dataset.labels[train_idx].mean()
    y_sd = max(dataset.labels[train_idx].std(), 1e-8)

    def build(idx):
        xs = []
        stats = None
        for i in idx:
            x = sel.transform(dataset.tensors[i])
            if cfg.norm == "global":
                if stats is None:  # fit on first training participant's windows
                    pass
                x, stats = normalize_features(x, "global", stats)
            else:
                x = normalize_features(x, "participant")
            xs.append(x.astype(np.float32))
        return np.stack(xs)

    # global statistics must come from training windows only
    if cfg.norm == "global":
        train_flat = np.concatenate(
            [sel.transform(dataset.tensors[i]) for i in train_idx]
        )
        mu = train_flat.mean(axis=0, keepdims=True)
        sd = np.maximum(train_flat.std(axis=0, keepdims=True), 1e-8)
        stats = (mu, sd)

        def build_global(idx):
            return np.stack([
                normalize_features(sel.transform(dataset.tensors[i]),
                                   "global", stats)[0].astype(np.float32)
                for i in idx
            ])
        build = build_global

    Xtr = build(train_idx)
    Xev = build(eval_idx)
    ytr = ((dataset.labels[train_idx] - y_mean) / y_sd).astype(np.float32)
    return Xtr, ytr, Xev, (y_mean, y_sd)


def _fit(X: np.ndarray, y: np.ndarray, cfg: Config, epochs: int,
         seed: int, aggregation: str, val=None, patience: int = 10):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = ESTAFSMS(X.shape[2], aggregation=aggregation)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-3)
    loss_fn = torch.nn.MSELoss()
    ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
    loader = DataLoader(ds, batch_size=32, shuffle=True)

    best_state, best_val, best_epoch, bad = None, np.inf, epochs, 0
    for ep in range(1, epochs + 1):
        model.train()
        for xb, yb in loader:
            xb_np = np.stack([augment(x.numpy(), rng) for x in xb])
            xb = torch.from_numpy(xb_np.astype(np.float32))
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        if val is not None:
            model.eval()
            with torch.no_grad():
                vx, vy, (ym, ys), scale = val
                pred = model(torch.from_numpy(vx)).numpy() * ys + ym
                pred = np.clip(pred, *scale)
                mae = np.abs(pred - vy).mean()
            if mae < best_val - 1e-9:
                best_val, best_epoch, bad = mae, ep, 0
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_epoch


def _predict(model, X: np.ndarray, y_scaler, scale_range) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        pred = model(torch.from_numpy(X)).numpy()
    ym, ys = y_scaler
    return np.clip(pred * ys + ym, *scale_range)


def nested_cv(dataset: Dataset, outer_seed: int = 0, inner_seed: int = 1,
              train_seed: int = 42, n_outer: int = 5, n_inner: int = 3,
              aggregation: str = "dual", grid=None, verbose: bool = True):
    """Run participant-wise nested CV; return OOF predictions and settings.

    Returns dict with keys: oof (n_participants,), selected (list of Config
    per outer fold), fold_of (fold index per participant).
    """
    grid = grid or GRID
    n = len(dataset.tensors)
    outer_folds = make_folds(n, n_outer, outer_seed)
    oof = np.full(n, np.nan)
    fold_of = np.full(n, -1)
    selected = []

    for fo, test_idx in enumerate(outer_folds):
        train_idx = np.setdiff1d(np.arange(n), test_idx)
        inner_folds = make_folds(len(train_idx), n_inner, inner_seed + fo)

        best_cfg, best_mae, best_epochs = None, np.inf, None
        for nf, nm, me, lr in grid:
            cfg = Config(nf, nm, me, lr)
            maes, epochs_list = [], []
            for fi in inner_folds:
                iv_idx = train_idx[fi]
                it_idx = np.setdiff1d(train_idx, iv_idx)
                Xtr, ytr, Xva, ys = _prep(dataset, it_idx, iv_idx, cfg)
                val = (Xva, dataset.labels[iv_idx], ys, dataset.scale_range)
                _, be = _fit(Xtr, ytr, cfg, cfg.max_epochs,
                             train_seed + fo, aggregation, val=val)
                model, _ = _fit(Xtr, ytr, cfg, be, train_seed + fo, aggregation)
                pred = _predict(model, Xva, ys, dataset.scale_range)
                maes.append(np.abs(pred - dataset.labels[iv_idx]).mean())
                epochs_list.append(be)
            m = float(np.mean(maes))
            if m < best_mae:
                best_mae, best_cfg = m, cfg
                best_epochs = int(round(np.mean(epochs_list)))

        cfg = best_cfg
        Xtr, ytr, Xte, ys = _prep(dataset, train_idx, test_idx, cfg)
        model, _ = _fit(Xtr, ytr, cfg, best_epochs, train_seed + fo, aggregation)
        oof[test_idx] = _predict(model, Xte, ys, dataset.scale_range)
        fold_of[test_idx] = fo
        selected.append(cfg)
        if verbose:
            print(f"outer fold {fo + 1}: {cfg}, refit epochs {best_epochs}, "
                  f"test MAE {np.abs(oof[test_idx] - dataset.labels[test_idx]).mean():.2f}")

    return {"oof": oof, "selected": selected, "fold_of": fold_of}
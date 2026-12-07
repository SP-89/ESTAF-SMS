"""End-to-end demo on SYNTHETIC data (no clinical data involved).

Generates synthetic resting-state-like EEG for a small cohort, embeds a
known score-spectral relationship, runs the full ESTAF-SMS pipeline
(preprocessing -> feature selection -> participant-wise nested CV ->
metrics) and prints pooled MAE / Pearson r / CCC / ICC(A,1).

Usage:
    python demo_synthetic.py [--participants 30] [--seconds 210]

The synthetic generator is a demonstration aid only; it does not
reproduce the clinical cohort or its results.
"""

from __future__ import annotations

import argparse

import numpy as np

from estaf_sms.preprocessing import (FS, CHANNELS_29, bandpass_filter,
                                     compute_log_psd)
from estaf_sms.training import Dataset, nested_cv
from estaf_sms import metrics


def synthetic_cohort(n_participants: int, seconds: int, seed: int = 7):
    """Synthetic EEG with a planted score-alpha-power relationship.

    Each participant has a latent score s in [0, 100]. Central-channel
    alpha (10 Hz) amplitude increases with s; broadband 1/f background
    and pink-ish noise provide realistic spectral structure.
    """
    rng = np.random.default_rng(seed)
    n_samples = int(seconds * FS)
    t = np.arange(n_samples) / FS
    tensors, labels = [], []
    central = [CHANNELS_29.index(c) for c in ("C3", "Cz", "C4")]

    for i in range(n_participants):
        s = rng.uniform(0, 100)
        eeg = np.zeros((n_samples, len(CHANNELS_29)))
        # 1/f background via filtered white noise
        white = rng.normal(size=(n_samples, len(CHANNELS_29)))
        spec = np.fft.rfft(white, axis=0)
        f = np.fft.rfftfreq(n_samples, 1 / FS)
        shaping = 1.0 / np.sqrt(np.maximum(f, 0.5))
        eeg += np.fft.irfft(spec * shaping[:, None], n=n_samples, axis=0)
        # score-dependent central alpha
        amp = 0.5 + 2.5 * (s / 100.0)
        phase = rng.uniform(0, 2 * np.pi, len(CHANNELS_29))
        alpha = np.sin(2 * np.pi * 10.0 * t[:, None] + phase)
        eeg[:, central] += amp * alpha[:, central]
        eeg = bandpass_filter(eeg)
        tensors.append(compute_log_psd(eeg))
        labels.append(s)
    return tensors, np.asarray(labels)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--participants", type=int, default=30)
    ap.add_argument("--seconds", type=int, default=210)
    ap.add_argument("--grid", choices=["full", "small"], default="small",
                    help="small = 4-config demo grid; full = 24-config paper grid")
    args = ap.parse_args()

    print(f"Generating synthetic cohort: {args.participants} participants, "
          f"{args.seconds} s each ...")
    tensors, labels = synthetic_cohort(args.participants, args.seconds)
    ds = Dataset(tensors=tensors, labels=labels, scale_range=(0.0, 100.0))

    grid = None
    if args.grid == "small":
        grid = [(30, "participant", 16, 0.005), (30, "participant", 16, 0.001),
                (30, "global", 16, 0.005), (300, "participant", 16, 0.005)]

    print("Running participant-wise nested cross-validation ...")
    out = nested_cv(ds, grid=grid)
    y, p = labels, out["oof"]

    print("\n=== Pooled out-of-fold results (synthetic demo) ===")
    print(f"MAE        : {metrics.mae(y, p):.2f}")
    print(f"Pearson r  : {metrics.pearson_r(y, p):.3f}")
    print(f"CCC        : {metrics.ccc(y, p):.3f}")
    print(f"ICC(A,1)   : {metrics.icc_a1(y, p):.3f}")
    a, b = metrics.ols(p, y)
    print(f"prediction-on-observation fit: a={a:.2f}, b={b:.3f}")
    bias, lo, hi = metrics.bland_altman(y, p)
    print(f"Bland-Altman bias {bias:.2f}, LoA [{lo:.2f}, {hi:.2f}]")
    pv, rb = metrics.wilcoxon_paired(p, y)
    print(f"signed-rank p={pv:.3f}, rank-biserial r={rb:.3f}")


if __name__ == "__main__":
    main()
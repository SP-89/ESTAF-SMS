"""Spectral preprocessing for ESTAF-SMS (reference implementation).

Implements the pipeline described in Section III of the manuscript:
  1. offset removal and 0.5-45 Hz band-pass filtering;
  2. overlapping 2-s candidate windows with a 1-s step;
  3. quarter-of-excess trimming from each end and 100 evenly spaced
     windows selected in chronological order;
  4. per-window temporal mean subtraction;
  5. single Hann-windowed modified periodogram per window (Welch with
     one segment), 2000-point FFT, 0.5-Hz bins over 0.5-45 Hz (90 bins),
     log-transformed PSD;
  6. global (training-fitted) or per-participant normalization.

Artifact removal (ICA) is performed upstream in EEGLAB and is not part
of this repository. Inputs here are already artifact-cleaned EEG arrays.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfiltfilt

FS = 1000                 # sampling rate (Hz)
WINDOW_S = 2.0            # window length (s)
STEP_S = 1.0              # candidate-window step (s)
N_WINDOWS = 100           # retained windows per recording
FREQ_LOW, FREQ_HIGH = 0.5, 45.0
FREQ_STEP = 0.5           # FFT bin spacing with a 2000-point FFT at 1 kHz
N_FREQ = 90               # retained frequency bins (0.5-45 Hz)
CLIP_RANGE = (-8.0, 8.0)  # clipping range for standardized features

CHANNELS_29 = [
    "Fp1", "Fpz", "Fp2", "F3", "F7", "Fz", "F4", "F8", "T7", "FC5",
    "FC1", "C3", "CP5", "CP1", "Cz", "FC2", "FC6", "C4", "CP2", "CP6",
    "T8", "P7", "P3", "Pz", "P4", "P8", "O1", "POz", "O2",
]
PERIPHERAL_CHANNELS = ["Fp1", "Fp2", "F7", "F8", "T7", "T8"]


def bandpass_filter(eeg: np.ndarray, fs: int = FS) -> np.ndarray:
    """Zero-phase Butterworth band-pass filter, 0.5-45 Hz.

    Parameters
    ----------
    eeg : (n_samples, n_channels) array, offset already removed upstream
        or removed here by the filter's high-pass component.
    """
    sos = butter(4, [FREQ_LOW, FREQ_HIGH], btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, eeg, axis=0)


def select_window_starts(n_samples: int, fs: int = FS,
                         n_windows: int = N_WINDOWS) -> np.ndarray:
    """Candidate windows -> quarter-excess trimming -> evenly spaced selection.

    Candidate windows have length ``WINDOW_S`` and step ``STEP_S``. When
    more than ``n_windows`` candidates exist, one quarter of the excess is
    discarded from each end; ``n_windows`` evenly spaced indices are then
    selected from the remaining candidates in chronological order.
    """
    win = int(round(WINDOW_S * fs))
    step = int(round(STEP_S * fs))
    n_candidates = (n_samples - win) // step + 1
    if n_candidates < n_windows:
        raise ValueError(
            f"recording provides {n_candidates} candidate windows, "
            f"fewer than the required {n_windows}"
        )
    excess = n_candidates - n_windows
    lo = excess // 4
    hi = n_candidates - excess // 4
    idx = np.unique(np.linspace(lo, hi - 1, n_windows).round().astype(int))
    if idx.size < n_windows:  # pathological short recordings: pad by repetition
        idx = np.resize(idx, n_windows)
    return idx * step


def compute_log_psd(eeg: np.ndarray, fs: int = FS,
                    n_windows: int = N_WINDOWS) -> np.ndarray:
    """Log-PSD tensor of shape (n_windows, n_channels, n_freq).

    Each selected window is mean-subtracted per channel and its PSD is
    estimated with a single Hann-windowed segment (modified periodogram,
    Welch with one segment), normalized by the window power U.
    """
    eeg = np.asarray(eeg, dtype=np.float64)
    win = int(round(WINDOW_S * fs))
    starts = select_window_starts(eeg.shape[0], fs, n_windows)
    w = np.hanning(win)
    U = np.mean(w ** 2)
    freqs = np.fft.rfftfreq(win, d=1.0 / fs)
    keep = (freqs >= FREQ_LOW - 1e-9) & (freqs <= FREQ_HIGH + 1e-9)
    if keep.sum() != N_FREQ:
        raise RuntimeError(f"expected {N_FREQ} frequency bins, got {keep.sum()}")

    segments = np.stack([eeg[s:s + win] for s in starts])      # (N, win, C)
    segments = segments - segments.mean(axis=1, keepdims=True)  # temporal mean
    spec = np.fft.rfft(segments * w[None, :, None], axis=1)
    psd = (np.abs(spec) ** 2) / (win * U)
    psd = psd[:, keep, :]                                       # (N, F, C)
    psd = np.transpose(psd, (0, 2, 1))                          # (N, C, F)
    return np.log(np.maximum(psd, 1e-12))


def normalize_features(x: np.ndarray, mode: str,
                       train_stats: tuple | None = None):
    """Normalize a (n_windows, n_features) log-PSD feature matrix.

    mode="global": standardize with training-partition mean/SD, then clip
    to [-8, 8]. ``train_stats`` = (mean, sd) fitted on training windows;
    when None, statistics are fitted from ``x`` (training call).

    mode="participant": label-free per-recording standardization using
    the mean and SD of each feature across this participant's windows.
    """
    x = np.asarray(x, dtype=np.float64)
    if mode == "participant":
        mu = x.mean(axis=0, keepdims=True)
        sd = x.std(axis=0, keepdims=True)
        return (x - mu) / np.maximum(sd, 1e-8)
    if mode == "global":
        if train_stats is None:
            mu = x.mean(axis=0, keepdims=True)
            sd = x.std(axis=0, keepdims=True)
            train_stats = (mu, np.maximum(sd, 1e-8))
        mu, sd = train_stats
        z = (x - mu) / sd
        return np.clip(z, *CLIP_RANGE), train_stats
    raise ValueError(f"unknown normalization mode: {mode}")


def zero_peripheral_channels(log_psd: np.ndarray,
                             channels: list[str] = CHANNELS_29) -> np.ndarray:
    """Input-restriction variant: set peripheral-channel inputs to zero."""
    out = log_psd.copy()
    idx = [channels.index(c) for c in PERIPHERAL_CHANNELS if c in channels]
    out[:, idx, :] = 0.0
    return out


def restrict_frequency(log_psd: np.ndarray, fmax: float = 13.0) -> np.ndarray:
    """Input-restriction variant: keep only bins up to ``fmax`` Hz."""
    freqs = np.arange(1, N_FREQ + 1) * FREQ_STEP
    out = log_psd.copy()
    out[:, :, freqs > fmax] = 0.0
    return out
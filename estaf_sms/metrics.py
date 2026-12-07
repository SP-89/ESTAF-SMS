"""Evaluation metrics and statistics (Section IV-E).

MAE, Pearson r, Lin's CCC, ICC(A,1), descriptive OLS fits in both
directions, Bland-Altman bias/LoA, participant-level BCa bootstrap CIs,
paired Wilcoxon signed-rank tests with Holm correction, and paired
bootstrap CIs for MAE differences between two models' fixed predictions.
"""

from __future__ import annotations

import numpy as np
from scipy import stats


def mae(y, p):
    return float(np.mean(np.abs(np.asarray(p) - np.asarray(y))))


def pearson_r(y, p):
    return float(stats.pearsonr(y, p).statistic)


def ccc(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    n = len(y)
    vy, vp = y.var(), p.var()                      # divisor n
    cov = np.mean((y - y.mean()) * (p - p.mean()))
    return float(2 * cov / (vy + vp + (y.mean() - p.mean()) ** 2))


def icc_a1(y, p):
    """Single-measure absolute-agreement ICC(A,1), two-way ANOVA form."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    n, k = len(y), 2
    Y = np.column_stack([y, p])
    grand = Y.mean()
    row_m = Y.mean(axis=1)
    col_m = Y.mean(axis=0)
    ss_r = k * np.sum((row_m - grand) ** 2)
    ss_c = n * np.sum((col_m - grand) ** 2)
    ss_t = np.sum((Y - grand) ** 2)
    ss_e = ss_t - ss_r - ss_c
    ms_r = ss_r / (n - 1)
    ms_c = ss_c / (k - 1)
    ms_e = ss_e / ((n - 1) * (k - 1))
    return float((ms_r - ms_e) /
                 (ms_r + (k - 1) * ms_e + k * (ms_c - ms_e) / n))


def ols(y, x):
    """Fit y = a + b x; return (a, b)."""
    b, a = np.polyfit(x, y, 1)
    return float(a), float(b)


def bland_altman(y, p):
    e = np.asarray(p) - np.asarray(y)
    bias, sd = float(e.mean()), float(e.std(ddof=1))
    return bias, bias - 1.96 * sd, bias + 1.96 * sd


def bca_ci(y, p, stat_fn, n_boot: int = 50000, seed: int = 20261018,
           alpha: float = 0.05):
    """Participant-level BCa bootstrap CI for stat_fn(y, p)."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    n = len(y)
    rng = np.random.default_rng(seed)
    theta = stat_fn(y, p)
    boots = np.empty(n_boot)
    idx_all = rng.integers(0, n, size=(n_boot, n))
    for b in range(n_boot):
        idx = idx_all[b]
        boots[b] = stat_fn(y[idx], p[idx])
    # bias correction
    z0 = stats.norm.ppf(np.mean(boots < theta))
    # acceleration via jackknife
    jack = np.array([stat_fn(np.delete(y, i), np.delete(p, i)) for i in range(n)])
    jm = jack.mean()
    acc = np.sum((jm - jack) ** 3) / (6 * (np.sum((jm - jack) ** 2) ** 1.5 + 1e-12))
    zl, zu = stats.norm.ppf(alpha / 2), stats.norm.ppf(1 - alpha / 2)
    a1 = stats.norm.cdf(z0 + (z0 + zl) / (1 - acc * (z0 + zl)))
    a2 = stats.norm.cdf(z0 + (z0 + zu) / (1 - acc * (z0 + zu)))
    lo, hi = np.quantile(boots, [np.clip(a1, 0, 1), np.clip(a2, 0, 1)])
    return float(theta), float(lo), float(hi)


def paired_mae_diff_ci(y, p_full, p_comp, n_boot: int = 50000,
                       seed: int = 20261024):
    """Paired BCa-style CI for MAE_full - MAE_comparator (fixed predictions)."""
    y = np.asarray(y, float)
    d = np.abs(np.asarray(p_full) - y) - np.abs(np.asarray(p_comp) - y)
    return bca_ci(d, np.zeros_like(d), lambda a, b: float(a.mean()),
                  n_boot=n_boot, seed=seed)


def wilcoxon_paired(x, y):
    """Two-sided signed-rank test on paired values; zero diffs excluded."""
    d = np.asarray(x, float) - np.asarray(y, float)
    d = d[d != 0]
    if d.size == 0:
        return 1.0, 0.0
    res = stats.wilcoxon(d, zero_method="wilcox", correction=False,
                         method="approx")
    w_plus = stats.rankdata(np.abs(d))[d > 0].sum()
    w_minus = stats.rankdata(np.abs(d))[d < 0].sum()
    r_rb = (w_plus - w_minus) / (w_plus + w_minus)
    return float(res.pvalue), float(r_rb)


def holm_correction(pvals: list[float]) -> list[float]:
    """Holm step-down adjustment within one family."""
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(running, 1.0)
    return adj.tolist()
# Metrics, stratified bootstrap and L90.
import numpy as np
from scipy import sparse

from .data import K


def confusion(y, yhat, k=K, w=None):
    code = np.asarray(y, dtype=np.int64) * k + np.asarray(yhat, dtype=np.int64)
    return np.bincount(code, weights=w, minlength=k * k).reshape(k, k)


def macro_f1_from_conf(C):
    C = np.asarray(C, dtype=np.float64)
    tp = np.einsum("...ii->...i", C)
    fp = C.sum(axis=-2) - tp
    fn = C.sum(axis=-1) - tp
    den = 2 * tp + fp + fn
    f1 = np.divide(2 * tp, den, out=np.zeros_like(den), where=den > 0)
    return f1.mean(axis=-1)


def accuracy_from_conf(C):
    C = np.asarray(C, dtype=np.float64)
    return np.einsum("...ii->...", C) / C.sum(axis=(-2, -1))


def recall_from_conf(C):
    C = np.asarray(C, dtype=np.float64)
    tp = np.einsum("...ii->...i", C)
    rows = C.sum(axis=-1)
    return np.divide(tp, rows, out=np.full_like(rows, np.nan), where=rows > 0)


def macro_f1(y, yhat, k=K):
    return float(macro_f1_from_conf(confusion(y, yhat, k)))


def accuracy(y, yhat):
    return float(np.mean(np.asarray(y) == np.asarray(yhat)))


def bootstrap_weights(partition, B, seed):
    """Multinomial resampling weights (B x n), resampling proteins within each partition."""
    rng = np.random.default_rng(seed)
    partition = np.asarray(partition)
    W = np.zeros((B, len(partition)), dtype=np.float32)
    for p in np.unique(partition):
        idx = np.flatnonzero(partition == p)
        W[:, idx] = rng.multinomial(len(idx), np.full(len(idx), 1.0 / len(idx)), size=B)
    return W


def boot_confusions(y, yhat, W, k=K):
    n = len(y)
    code = np.asarray(y, dtype=np.int64) * k + np.asarray(yhat, dtype=np.int64)
    S = sparse.csr_matrix((np.ones(n, dtype=np.float32), (np.arange(n), code)), shape=(n, k * k))
    Cb = np.asarray((S.T @ W.T)).T
    return Cb.reshape(-1, k, k)


def l90(xs, ys, y_full, thr=0.9):
    """Smallest fraction whose score reaches thr x the full-length score.

    xs: ascending fractions below 1, ys: scores there, y_full: score at fraction 1.
    Returns (value, censored). censored=True means the curve is already above the line at xs[0].
    """
    xs = list(xs) + [1.0]
    ys = list(ys) + [y_full]
    target = thr * y_full
    if not np.isfinite(target) or y_full <= 0:
        return np.nan, False
    if ys[0] >= target:
        return float(xs[0]), True
    for j in range(1, len(xs)):
        if ys[j] >= target:
            x0, x1, y0, y1 = xs[j - 1], xs[j], ys[j - 1], ys[j]
            return float(x0 + (target - y0) / (y1 - y0) * (x1 - x0)), False
    return np.nan, False


def percentile_ci(a, lo=2.5, hi=97.5):
    a = np.asarray(a, dtype=float)
    a = a[np.isfinite(a)]
    if len(a) == 0:
        return (np.nan, np.nan)
    return (float(np.percentile(a, lo)), float(np.percentile(a, hi)))

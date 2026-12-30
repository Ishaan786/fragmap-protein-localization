# Split conformal prediction for classification ("I am not sure"), with calibration
# done separately inside bins of the OBSERVED fragment length (Mondrian conformal).
# Score: 1 - probability of the true class. Prediction set: every class whose
# probability is at least 1 - qhat.
import numpy as np

LEN_EDGES = (20, 40, 80, 150, 300)     # bins: <20, 20-39, 40-79, 80-149, 150-299, >=300
N_BINS = len(LEN_EDGES) + 1
BIN_NAMES = ["<20", "20-39", "40-79", "80-149", "150-299", ">=300"]


def length_bin(n):
    return np.digitize(np.asarray(n), LEN_EDGES)


def lac_scores(proba, y):
    return 1.0 - proba[np.arange(len(y)), np.asarray(y, dtype=np.int64)]


def qhat(scores, alpha):
    """Finite-sample split-conformal quantile. Returns +inf if there are too few scores."""
    scores = np.asarray(scores)
    n = len(scores)
    k = int(np.ceil((n + 1) * (1.0 - alpha)))
    if n == 0 or k > n:
        return np.inf
    return float(np.partition(scores, k - 1)[k - 1])


def global_qhat(scores, alpha):
    return np.full(N_BINS, qhat(scores, alpha))


def mondrian_qhat(scores, bins, alpha, min_cal=100):
    """One threshold per length bin; bins with fewer than min_cal calibration points use the global one."""
    g = qhat(scores, alpha)
    out = np.empty(N_BINS)
    for b in range(N_BINS):
        s = scores[bins == b]
        out[b] = qhat(s, alpha) if len(s) >= min_cal else g
    return out


def prediction_sets(proba, bins, qh):
    thr = 1.0 - qh[bins]
    return proba >= thr[:, None]


def evaluate_sets(sets, y, proba=None):
    """Coverage, mean set size, share of singleton sets, accuracy of singletons, empty-set share."""
    y = np.asarray(y, dtype=np.int64)
    size = sets.sum(axis=1)
    covered = sets[np.arange(len(y)), y]
    single = size == 1
    out = {
        "n": int(len(y)),
        "coverage": float(covered.mean()) if len(y) else np.nan,
        "mean_size": float(size.mean()) if len(y) else np.nan,
        "singleton_share": float(single.mean()) if len(y) else np.nan,
        "empty_share": float((size == 0).mean()) if len(y) else np.nan,
        "singleton_accuracy": float(covered[single].mean()) if single.any() else np.nan,
    }
    return out

"""Distance statistics of a point cloud (41 numbers that depend only on distances and on N)."""
import numpy as np
from scipy.special import digamma
from sklearn.metrics import pairwise_distances
from sklearn.neighbors import NearestNeighbors

KMAX = 96
KS_LIKELIHOOD = [4, 8, 16, 32, 64, 96]
KS_RATIO = [1, 2, 4, 8, 16, 32, 48]
N_STATS = 41

# Column indices in the statistics vector.
LOG_ESTIMATES = list(range(0, 26, 2))          # 13 log estimates (6 likelihood, 7 ratio)
SPREADS = [c + 1 for c in LOG_ESTIMATES]       # relative spread of each per-point statistic
LOG_N = 26
MEDIAN_16, IQR_16 = 27, 28
SUBSAMPLE = list(range(29, 37))                # estimates on a random half and a random quarter
LOGLOG = [37, 38, 39, 40]
ANCHOR = [0, 2, 4, 6, 12, 14, 16, 18]          # likelihood k = 4, 8, 16, 32 and ratio k = 1, 2, 4, 8


def _log_neighbor_distances(x, centers, k, times=None, window=0.0):
    if times is not None:                          # leave out neighbors that were recorded within the time window
        dist = pairwise_distances(x[centers], x)
        dist[np.abs(times[centers][:, None] - times[None, :]) <= window] = np.inf
        dist = np.sort(np.partition(dist, k - 1, axis=1)[:, :k], axis=1)
        return np.log(np.maximum(dist, 1e-12))
    nn = NearestNeighbors(n_neighbors=k + 1, algorithm="brute" if x.shape[1] > 10 else "auto").fit(x)
    dist, _ = nn.kneighbors(x[centers])
    return np.log(np.maximum(dist[:, 1:], 1e-12))


def _multiscale(logr, k_max):
    out = []
    for k in KS_LIKELIHOOD:
        kk = min(k, k_max)
        m = (logr[:, kk - 1:kk] - logr[:, :kk - 1]).mean(axis=1)
        mbar = max(m.mean(), 1e-9)
        out += [np.log(1.0 / mbar), m.std() / mbar]
    for k in KS_RATIO:
        k2 = min(2 * k, k_max)
        k1 = min(k, k2 - 1) if k2 > 1 else 1
        rho = logr[:, k2 - 1] - logr[:, k1 - 1]
        c = digamma(k2) - digamma(k1)
        rbar = max(rho.mean(), 1e-9)
        out += [np.log(c / rbar), rho.std() / rbar]
    return out


def distance_statistics(x, n_centers=1000, seed=0, times=None, window=0.0):
    """Return the 41 distance statistics of the point cloud x (shape N x D).

    Up to n_centers points are chosen at random as center points; seed fixes that choice. For a recorded trajectory,
    times holds the time of every point, and points recorded within the time window do not count as neighbors.
    """
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[0]
    k_max = min(KMAX, n - 1)
    centers = rng.choice(n, size=min(n_centers, n), replace=False)
    logr = _log_neighbor_distances(x, centers, k_max, times, window)
    f = _multiscale(logr, k_max) + [np.log(n)]

    kk = min(16, k_max)
    m = (logr[:, kk - 1:kk] - logr[:, :kk - 1]).mean(axis=1)
    local = np.log(1.0 / np.maximum(m, 1e-9))
    loglog = []
    for (k2, k1) in ((2, 1), (4, 2), (8, 4), (16, 8)):
        lr = logr[:, min(k2, k_max) - 1] - logr[:, min(k1, k_max - 1) - 1]
        loglog.append(np.mean(-np.log(np.maximum(lr[lr > 1e-12], 1e-12))))
    f += [np.median(local), np.subtract(*np.percentile(local, [75, 25]))]

    for frac in (0.5, 0.25):
        ns = max(48, int(n * frac))
        sub = rng.choice(n, ns, replace=False)
        xs = x[sub]
        ks = min(32, ns - 1)
        lr = _log_neighbor_distances(xs, rng.choice(ns, min(500, ns), replace=False), ks, None if times is None else times[sub], window)
        for k in (8, 32):
            kk = min(k, ks)
            mm = (lr[:, kk - 1:kk] - lr[:, :kk - 1]).mean(axis=1)
            f.append(np.log(1.0 / max(mm.mean(), 1e-9)))
        for k in (1, 4):
            k2 = min(2 * k, ks)
            rho = lr[:, k2 - 1] - lr[:, k - 1]
            f.append(np.log((digamma(k2) - digamma(k)) / max(rho.mean(), 1e-9)))
    return np.array(f + loglog)


def anchor_log(stats):
    """Log of the anchor: median of the eight small-scale log estimates."""
    stats = np.atleast_2d(stats)
    return np.median(stats[:, ANCHOR], axis=1)

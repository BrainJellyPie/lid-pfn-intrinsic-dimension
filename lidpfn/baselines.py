"""Classical estimators used for comparison."""
import time
import warnings
import numpy as np
from scipy.special import gammaln, hyp2f1
from scipy.optimize import minimize_scalar
from sklearn.neighbors import NearestNeighbors

warnings.filterwarnings("ignore")


def scikit_dimension_estimators(danco_max_dim=None):
    import skdim
    return {
        "lPCA": lambda: skdim.id.lPCA(), "MLE": lambda: skdim.id.MLE(), "TwoNN": lambda: skdim.id.TwoNN(),
        "CorrInt": lambda: skdim.id.CorrInt(), "FisherS": lambda: skdim.id.FisherS(), "MADA": lambda: skdim.id.MADA(),
        "KNN": lambda: skdim.id.KNN(), "MiND-ML": lambda: skdim.id.MiND_ML(D=100), "MOM": lambda: skdim.id.MOM(),
        "TLE": lambda: skdim.id.TLE(), "GRIDE": lambda: skdim.id.GRIDE(n1=4),
        "DANCo": lambda: skdim.id.DANCo(D=danco_max_dim, random_state=0)}


# ---------------------------------------------------------------- L2N2 (Ong, Bobrowski, Reinert and Skraba)
def _log_nn(x, k):
    nn = NearestNeighbors(n_neighbors=k + 1, algorithm="brute" if x.shape[1] > 10 else "auto").fit(x)
    dist, _ = nn.kneighbors(x)
    return np.log(np.maximum(dist[:, 1:], 1e-12))


def l2n2_statistic(x, k=2, j=1):
    logr = _log_nn(x, k)
    lr = logr[:, k - 1] - logr[:, j - 1]
    lr = lr[lr > 1e-12]
    return float(np.mean(-np.log(lr)))


_L2N2_CAL = {}


def l2n2_calibration(n, dims=tuple(range(1, 41)), reps=4, seed=0):
    """Least-squares fit of log d on the statistic for Gaussian samples of size n."""
    key = (n, tuple(dims))
    if key not in _L2N2_CAL:
        rng = np.random.default_rng(seed)
        xs, ys = [], []
        for d in dims:
            for _ in range(reps):
                xs.append(l2n2_statistic(rng.standard_normal((n, d))))
                ys.append(np.log(d))
        a = np.c_[np.array(xs), np.ones(len(xs))]
        _L2N2_CAL[key] = np.linalg.lstsq(a, np.array(ys), rcond=None)[0]
    return _L2N2_CAL[key]


def l2n2(x, dims=tuple(range(1, 41)), coef=None):
    alpha, beta = l2n2_calibration(len(x), dims) if coef is None else coef
    return float(np.exp(alpha * l2n2_statistic(x) + beta))


# ---------------------------------------------------------------- FCI (Erba, Gherardi and Rotondo)
def _fci_curve(r, d):
    u = r ** 2 / 2.0 - 1.0
    c = np.exp(gammaln(d / 2.0) - gammaln((d - 1) / 2.0)) / np.sqrt(np.pi)
    return 0.5 + c * u * hyp2f1(0.5, (3.0 - d) / 2.0, 1.5, u ** 2)


def fci(x, n_pairs=300000, seed=0):
    """Least-squares fit of the full correlation integral of the centered data projected on the unit sphere."""
    rng = np.random.default_rng(seed)
    y = x - x.mean(0)
    nr = np.linalg.norm(y, axis=1)
    y = y[nr > 1e-12] / nr[nr > 1e-12, None]
    n = len(y)
    i, j = rng.integers(0, n, n_pairs), rng.integers(0, n, n_pairs)
    keep = i != j
    r = np.sort(np.linalg.norm(y[i[keep]] - y[j[keep]], axis=1))
    grid = np.linspace(0.02, 1.98, 99)
    emp = np.searchsorted(r, grid) / len(r)
    return float(minimize_scalar(lambda d: np.sum((_fci_curve(grid, d) - emp) ** 2), bounds=(1.01, 400), method="bounded").x)


# ---------------------------------------------------------------- runners
def classical_estimates(x, include=None, danco_max_dim=None, skip=()):
    """All classical estimators with their standard settings. Returns (estimates, seconds)."""
    est, sec = {}, {}
    for name, make in scikit_dimension_estimators(danco_max_dim).items():
        if name in skip or (include is not None and name not in include):
            continue
        t = time.time()
        try:
            est[name] = float(make().fit(x).dimension_)
        except Exception:
            est[name] = float("nan")
        sec[name] = time.time() - t
    if "L2N2" not in skip and (include is None or "L2N2" in include):
        t = time.time()
        est["L2N2"] = l2n2(x)
        sec["L2N2"] = time.time() - t
    return est, sec


def tuning_options(x, slow=True):
    """Estimates of the classical estimators at each option considered when they are tuned (slow: include DANCo)."""
    import skdim
    out = {}

    def run(name, f):
        try:
            out[name] = float(f())
        except Exception:
            out[name] = float("nan")

    for frac in (0.05, 0.1, 0.2):
        run(f"TwoNN discard {frac}", lambda: skdim.id.TwoNN(discard_fraction=frac).fit(x).dimension_)
    for k in (5, 10, 20, 40):
        run(f"MLE k={k}", lambda: skdim.id.MLE().fit(x, n_neighbors=k).dimension_)
        run(f"TLE k={k}", lambda: skdim.id.TLE(epsilon=0.0001).fit(x, n_neighbors=k).dimension_)
    gride = {}
    for n1 in (1, 2, 4, 8, 16):
        run(f"GRIDE n1={n1}", lambda: skdim.id.GRIDE(n1=n1).fit(x).dimension_)
        gride[n1] = out[f"GRIDE n1={n1}"]
    v = np.array([gride[k] for k in sorted(gride)])
    if np.any(np.isfinite(v)):
        rel = np.abs(np.diff(v)) / np.maximum(v[:-1], 1e-9)
        i = int(np.nanargmin(rel))
        out["GRIDE plateau"] = float((v[i] + v[i + 1]) / 2)
    if slow:
        run("DANCo D=ambient", lambda: skdim.id.DANCo(random_state=0).fit(x).dimension_)
        run("DANCo D=100", lambda: skdim.id.DANCo(D=100, random_state=0).fit(x).dimension_)
    run("MiND-ML D=100", lambda: skdim.id.MiND_ML(D=100).fit(x).dimension_)
    out["L2N2 statistic"] = l2n2_statistic(x)
    run("FCI", lambda: fci(x))
    return out

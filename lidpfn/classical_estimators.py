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
    i, j = i[i != j], j[i != j]
    r = np.sort(np.concatenate([np.linalg.norm(y[i[k:k + 10000]] - y[j[k:k + 10000]], axis=1) for k in range(0, len(i), 10000)]))
    grid = np.linspace(0.02, 1.98, 99)
    emp = np.searchsorted(r, grid) / len(r)
    return float(minimize_scalar(lambda d: np.sum((_fci_curve(grid, d) - emp) ** 2), bounds=(1.01, 400), method="bounded").x)


# ---------------------------------------------------------------- GeoMLE (Gomtsyan, Mokrov, Panov and Yanovich)
GEOMLE_RANGES = ((5, 20), (10, 40), (20, 60))


def geomle(x, k1=10, k2=40, outer=10, inner=20, alpha=5e-3, seed=0):
    """Maximum-likelihood estimates at k1..k2 over bootstrap samples, extrapolated to radius zero at every point.

    The calculation and the parameters are the same as in the published implementation; one list of neighbors per data set is used.
    """
    n, dim = x.shape
    m = min(n - 1, int(2.6 * k2 + 30))
    dist, ind = NearestNeighbors(n_neighbors=m + 1, algorithm="brute").fit(x).kneighbors(x)
    own = ind == np.arange(n)[:, None]
    own[~own.any(1), -1] = True
    dist, ind = dist[~own].reshape(n, m), ind[~own].reshape(n, m)
    logd = np.log(dist)
    rng = np.random.RandomState(seed)
    ks = np.arange(k1, k2 + 1)
    out = []
    for _ in range(outer):
        s1, s2, radius = (np.zeros((n, len(ks))) for _ in range(3))
        for _ in range(inner):
            chosen = np.zeros(n, bool)
            chosen[rng.randint(0, n - 1, size=n)] = True
            order = np.argsort(~chosen[ind], axis=1, kind="stable")[:, :k2]
            logr = np.take_along_axis(logd, order, 1)
            total = np.cumsum(logr, axis=1)
            j = ks - 1
            est = (ks - 2)[None] / (j[None] * logr[:, j] - total[:, j - 1])
            s1 += est
            s2 += est ** 2
            radius += np.take_along_axis(dist, order, 1)[:, j]
        y, radius = s1 / inner, radius / inner
        sd = np.sqrt(np.maximum((s2 - inner * y ** 2) / (inner - 1), 0))
        w = 1 / np.maximum(sd, 1e-300)
        a = np.stack([radius, radius ** 2], 2)
        am = (w[..., None] * a).sum(1) / w.sum(1, keepdims=True)
        ym = (w * y).sum(1) / w.sum(1)
        ac, yc = a - am[:, None], y - ym[:, None]
        gram = np.einsum("nk,nka,nkb->nab", w, ac, ac) + alpha * np.eye(2)
        slope = np.linalg.solve(gram, np.einsum("nk,nka,nk->na", w, ac, yc)[..., None])[..., 0]
        out.append(min(max((ym - (am * slope).sum(1)).mean(), 0), dim))
    return float(np.mean(out))


_DANCO_CAL = {}


def danco_reused(x, max_dim=100):
    """DANCo with its standard settings; the calibration depends only on the sample size and is stored."""
    import copy
    import skdim
    n = len(x)
    if n not in _DANCO_CAL:
        start = np.random.default_rng(0).standard_normal((n, 5))
        _DANCO_CAL[n] = skdim.id.DANCo(D=100, random_state=0).fit(start).calibration_data_
    cal = copy.deepcopy(_DANCO_CAL[n])
    cal.update(calibration_data=cal["calibration_data"][:max_dim], maxdim=min(max_dim, cal["maxdim"]))
    try:
        return float(skdim.id.DANCo(D=max_dim, random_state=0, calibration_data=cal).fit(x).dimension_)
    except Exception:
        return float("nan")


def danco_precomputed(x):
    """DANCo with the calibration table that is distributed with scikit-dimension."""
    import skdim
    return float(skdim.id.DANCo(ver="DANCoFit", D=min(100, x.shape[1])).fit(x).dimension_)


# ---------------------------------------------------------------- curvature-adjusted PCA (Gilbert and O'Neill)
CA_PCA_NEIGHBORS = (10, 15, 20, 30, 50, 75, 100)


def ca_pca(x, neighbors=CA_PCA_NEIGHBORS, n_points=500, max_dim=100, seed=0):
    """Local PCA whose eigenvalues are calibrated on a quadratic embedding; mean over random base points, for each neighborhood size."""
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    x = x - x.mean(axis=0)
    n, ambient = x.shape
    sizes = [k for k in neighbors if k + 1 < n]
    base = rng.choice(n, min(n_points, n), replace=False)
    dist, index = NearestNeighbors(n_neighbors=max(sizes) + 2, algorithm="brute" if ambient > 10 else "auto").fit(x).kneighbors(x[base])
    gram = x @ x.T if ambient >= min(sizes) else None
    out = {}
    for k in sizes:
        r = (dist[:, k] + dist[:, k + 1]) / 2
        near = index[:, 1:k + 1]
        if ambient >= k:                                    # inner products of the centered neighbors: same nonzero eigenvalues
            g = gram[near[:, :, None], near[:, None, :]]
            m = g.mean(axis=1, keepdims=True)
            small = g - m - m.transpose(0, 2, 1) + g.mean(axis=(1, 2), keepdims=True)
        else:
            y = x[near] - x[near].mean(axis=1, keepdims=True)
            small = y.transpose(0, 2, 1) @ y
        ev = np.maximum(np.linalg.eigvalsh(small)[:, ::-1], 0) / (k - 1) / np.maximum(r, 1e-12)[:, None] ** 2
        dims = np.arange(1, min(ambient, max_dim, k) + 1)       # k neighbors span at most k dimensions
        lam = np.zeros((len(base), max(len(dims), ev.shape[1])))
        lam[:, :ev.shape[1]] = ev
        first, second = np.cumsum(lam, axis=1)[:, dims - 1], np.cumsum(lam ** 2, axis=1)[:, dims - 1]
        tail = lam.sum(axis=1, keepdims=True) - first
        shift = 1 / (dims + 2) - (3 * dims + 4) / (dims * (dims + 4)) * tail                     # target minus curvature correction
        norm = np.sqrt(np.maximum(second - 2 * shift * first + dims * shift ** 2, 0))
        out[k] = float(dims[np.argmin(norm + 2 * tail, axis=1)].mean())
    return out


# ---------------------------------------------------------------- corrected median FSA (Benko and colleagues)
_FSA_CAL = {}
FSA_DIMENSIONS = (2, 3, 4, 5, 6, 8, 10, 13, 17, 22, 28, 35, 45, 55, 67, 80)


def median_fsa(first, second):
    """Median over the points of log 2 / log(R_2k / R_k)."""
    ratio = np.maximum(np.log(np.maximum(second, 1e-300)) - np.log(np.maximum(first, 1e-300)), 1e-12)
    return float(np.median(np.log(2) / ratio))


def _neighbor_pair(x, k):
    dist, _ = NearestNeighbors(n_neighbors=2 * k + 1, algorithm="brute" if x.shape[1] > 10 else "auto").fit(x).kneighbors(x)
    return dist[:, k], dist[:, 2 * k]


def fsa_calibration(n, k=5, reps=15, seed=0):
    """Least-squares fit of log(D / d) on the powers -1, 1, 2 and 3 of the median d for uniform cubes of dimension D with n points."""
    if (n, k) not in _FSA_CAL:
        rng = np.random.default_rng(seed)
        d, true = [], []
        for dim in FSA_DIMENSIONS:
            for _ in range(reps):
                d.append(median_fsa(*_neighbor_pair(rng.random((n, dim)), k)))
                true.append(dim)
        d, true = np.array(d), np.array(true, float)
        coef = np.linalg.lstsq(np.stack([1 / d, d, d ** 2, d ** 3], 1), np.log(true / d), rcond=None)[0]
        _FSA_CAL[(n, k)] = coef, d.max()
    return _FSA_CAL[(n, k)]


def corrected_fsa(x, k=5, sizes=(300, 500, 1000, 2000, 2500)):
    """Median FSA estimate with the finite-sample correction fitted on cubes of the closest sample size."""
    d = median_fsa(*_neighbor_pair(x, k))
    coef, top = fsa_calibration(min(sizes, key=lambda n: abs(np.log(n / len(x)))), k)
    e = min(d, top)                                     # no extrapolation of the polynomial above the fitted range
    return float(d * np.exp(coef @ np.array([1 / e, e, e ** 2, e ** 3])))


def ess(x, k=100, batch=100):
    """Expected simplex skewness (Johnsson, Soneson and Fontes) for pairs of centered neighbors; mean of the estimates at all points.

    Same result as scikit-dimension with its standard parameters, computed from inner products.
    """
    n = np.arange(1, 1001)
    reference = np.r_[0.0, np.exp(2 * gammaln(n[1:] / 2) - gammaln((n[1:] + 1) / 2) - gammaln((n[1:] - 1) / 2))]
    k = min(k, len(x) - 1)
    near = NearestNeighbors(n_neighbors=k + 1, algorithm="brute" if x.shape[1] > 10 else "auto").fit(x).kneighbors(x)[1][:, 1:]
    upper = np.triu_indices(k, 1)
    centered = x - x.mean(axis=0)
    inner = centered @ centered.T if x.shape[1] > 2 * k else None
    skewness = []
    for i in range(0, len(x), batch):
        ix = near[i:i + batch]
        if inner is None:
            y = x[ix] - x[ix].mean(axis=1, keepdims=True)
            gram = y @ y.transpose(0, 2, 1)
        else:                                           # many variables: center the inner products of the points instead
            g = inner[ix[:, :, None], ix[:, None, :]]
            m = g.mean(axis=1, keepdims=True)
            gram = g - m - m.transpose(0, 2, 1) + g.mean(axis=(1, 2), keepdims=True)
        square = np.einsum("nii->ni", gram)
        product = (square[:, :, None] * square[:, None, :])[:, upper[0], upper[1]]
        area = np.sqrt(np.maximum(product - gram[:, upper[0], upper[1]] ** 2, 0))
        skewness.append(area.sum(axis=1) / np.sqrt(product).sum(axis=1))
    return float(np.interp(np.concatenate(skewness), reference, n).mean())


# ---------------------------------------------------------------- all classical estimators, and their options for tuning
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

    def add(name, f):
        try:
            out[name] = float(f())
        except Exception:
            out[name] = float("nan")

    for frac in (0.05, 0.1, 0.2):
        add(f"TwoNN discard {frac}", lambda: skdim.id.TwoNN(discard_fraction=frac).fit(x).dimension_)
    for k in (5, 10, 20, 40):
        add(f"MLE k={k}", lambda: skdim.id.MLE().fit(x, n_neighbors=k).dimension_)
        add(f"TLE k={k}", lambda: skdim.id.TLE(epsilon=0.0001).fit(x, n_neighbors=k).dimension_)
    gride = {}
    for n1 in (1, 2, 4, 8, 16):
        add(f"GRIDE n1={n1}", lambda: skdim.id.GRIDE(n1=n1).fit(x).dimension_)
        gride[n1] = out[f"GRIDE n1={n1}"]
    v = np.array([gride[k] for k in sorted(gride)])
    if np.any(np.isfinite(v)):
        rel = np.abs(np.diff(v)) / np.maximum(v[:-1], 1e-9)
        i = int(np.nanargmin(rel))
        out["GRIDE plateau"] = float((v[i] + v[i + 1]) / 2)
    if slow:
        add("DANCo D=ambient", lambda: skdim.id.DANCo(random_state=0).fit(x).dimension_)
        add("DANCo D=100", lambda: skdim.id.DANCo(D=100, random_state=0).fit(x).dimension_)
        add("DANCo precomputed calibration", lambda: danco_precomputed(x))
    add("MiND-ML D=100", lambda: skdim.id.MiND_ML(D=100).fit(x).dimension_)
    out["L2N2 statistic"] = l2n2_statistic(x)
    add("FCI", lambda: fci(x))
    for k1, k2 in GEOMLE_RANGES:
        add(f"GeoMLE k={k1}..{k2}", lambda: geomle(np.unique(x, axis=0), k1, k2))
    return out

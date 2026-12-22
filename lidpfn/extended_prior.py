"""Extension of the synthetic prior to periodic coordinates, products of spheres, heavy tails and strongly skewed densities."""
import numpy as np

KINDS = ["periodic", "sphere_product", "heavy_tailed", "skewed"]


def _draw_dimension(rng):
    u = rng.random()
    return int(rng.integers(1, 13)) if u < 0.5 else (int(rng.integers(13, 41)) if u < 0.85 else int(rng.integers(41, 81)))


def _spheres(rng, n, dims):
    blocks = []
    for a in dims:
        g = rng.standard_normal((n, a + 1))
        blocks.append(g / np.linalg.norm(g, axis=1, keepdims=True) * np.exp(rng.uniform(-np.log(3), np.log(3)) * 0.5))
    return blocks


def sample_extended_manifold(rng, kind=None, noise_prob=0.35, noise_max=0.3):
    """One noisy point cloud; dimension, sample size, stretching and noise follow the main prior."""
    kind = str(rng.choice(KINDS)) if kind is None else kind
    d = _draw_dimension(rng)
    n = int(np.exp(rng.uniform(np.log(250), np.log(6000))))
    if kind == "sphere_product":
        parts = min(d, int(rng.integers(2, 5)))
        cuts = np.sort(rng.choice(np.arange(1, d), parts - 1, replace=False)) if parts > 1 else np.array([], int)
        x = np.concatenate(_spheres(rng, n, np.diff(np.r_[0, cuts, d])), 1)
    else:
        if kind == "heavy_tailed":
            nu = np.exp(rng.uniform(0, np.log(30)))
            z = rng.standard_normal((n, d)) / np.sqrt(rng.chisquare(nu, n) / nu)[:, None]
        elif kind == "skewed":
            z = rng.random((n, d)) ** np.exp(rng.uniform(np.log(1.5), np.log(4)))
        else:
            z = rng.random((n, d))
        u = rng.random()
        if u >= 0.55:
            z = z * np.exp(rng.uniform(-2.3, 2.3, d) * rng.random())
        elif u >= 0.3:
            z = z * np.exp(rng.uniform(-0.7, 0.7, d))
        if kind == "periodic":
            p = int(rng.integers(1, d + 1))
            arc = rng.uniform(np.pi, 2 * np.pi) if rng.random() < 0.5 else 2 * np.pi
            scale = z[:, :p].max(0)
            angle = arc * z[:, :p] / scale
            radius = scale / arc if rng.random() < 0.5 else np.exp(rng.uniform(-np.log(3), np.log(3), p)) / arc
            x = np.concatenate([radius * np.cos(angle), radius * np.sin(angle), z[:, p:]], 1)
        else:
            x = z
    dim = x.shape[1]
    eta = 0.0
    if rng.random() < noise_prob:
        s = x[rng.choice(n, min(n, 200), replace=False)]
        dd = np.sqrt(np.maximum(((s[:, None, :] - s[None, :, :]) ** 2).sum(-1), 0))
        np.fill_diagonal(dd, np.inf)
        eta = rng.uniform(0.0, noise_max)
        x = x + rng.standard_normal(x.shape) * eta * np.median(dd.min(axis=1)) / np.sqrt(dim)
    return x, d, dict(N=n, D=dim, kind=kind, noise=eta)

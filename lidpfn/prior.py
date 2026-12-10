"""Synthetic prior: a random generator of training manifolds of known dimension."""
import numpy as np

# Distributions of the points z before scaling and mapping (drawn with equal probability).
LATENT = ["cube", "gaussian", "sphere", "ball", "beta", "mixture"]
# Maps from z to the measured coordinates (drawn with equal probability).
MAPS = ["flat_padded", "sine_waves", "polynomial", "trigonometric", "flat", "gp_field"]


def _latent(rng, d, n):
    kind = str(rng.choice(LATENT))
    if kind == "cube":
        z = rng.random((n, d))
    elif kind == "gaussian":
        z = rng.standard_normal((n, d)) * 0.3
    elif kind == "sphere":
        z = rng.standard_normal((n, d + 1))
        z /= np.linalg.norm(z, axis=1, keepdims=True)
    elif kind == "ball":
        g = rng.standard_normal((n, d))
        g /= np.linalg.norm(g, axis=1, keepdims=True)
        z = g * rng.random((n, 1)) ** (1.0 / d)
    elif kind == "beta":
        a, b = rng.uniform(0.5, 3.0, 2)
        z = rng.beta(a, b, (n, d))
    else:
        nc = int(rng.integers(2, 5))
        centers = rng.random((nc, d))
        labels = rng.integers(0, nc, n)
        z = centers[labels] + rng.standard_normal((n, d)) * rng.uniform(0.1, 0.4)
    return z, kind


def sample_manifold(rng, d=None, n=None, map_kind=None, noise=None, stretch=None,
                    gp_scale="sqrt", noise_prob=0.35, noise_max=0.3):
    """Draw one point cloud around a smooth manifold of known dimension.

    Parameters
    ----------
    rng : numpy.random.Generator
    d, n : dimension and sample size; drawn from the prior when None.
    map_kind : one of MAPS, or None to draw it.
    noise : None (drawn), False, True (fraction drawn) or a noise fraction.
    stretch : None (drawn) or one of "none", "mild", "strong".
    gp_scale : "sqrt" scales the GP length scale with the square root of the number of
        coordinates of z (main prior); "fixed" draws it without that factor (comparison prior).
    noise_prob, noise_max : probability of adding noise and largest noise fraction.

    Returns
    -------
    x : (n, D) array, d : int, meta : dict
    """
    if d is None:
        u = rng.random()
        d = int(rng.integers(1, 13)) if u < 0.5 else (int(rng.integers(13, 41)) if u < 0.85 else int(rng.integers(41, 81)))
    if n is None:
        n = int(np.exp(rng.uniform(np.log(250), np.log(6000))))
    z, kind = _latent(rng, d, n)
    m = z.shape[1]

    u = rng.random() if stretch is None else {"none": 0.0, "mild": 0.4, "strong": 0.9}[stretch]
    if u < 0.3:
        stretch = "none"
    elif u < 0.55:
        stretch = "mild"
        z = z * np.exp(rng.uniform(-0.7, 0.7, m))
    else:
        stretch = "strong"
        z = z * np.exp(rng.uniform(-2.3, 2.3, m) * rng.random())

    if map_kind is None:
        map_kind = str(rng.choice(MAPS))
    blocks = [z]
    if map_kind == "sine_waves":
        ne = int(rng.integers(1, 2 * m + 2))
        freq = np.exp(rng.uniform(np.log(0.5), np.log(6.0)))
        amp = np.exp(rng.uniform(np.log(0.05), np.log(1.0)))
        w = rng.standard_normal((m, ne)) * freq / np.sqrt(min(m, 4))
        w = w * (rng.random((m, ne)) < min(1.0, 4.0 / m))
        blocks.append(amp * np.sin(z @ w + rng.uniform(0, 2 * np.pi, ne)))
    elif map_kind == "polynomial":
        ne = int(rng.integers(1, m + 2))
        amp = np.exp(rng.uniform(np.log(0.1), np.log(2.0)))
        i = rng.integers(0, m, ne)
        j = rng.integers(0, m, ne)
        blocks.append(amp * z[:, i] * z[:, j])
    elif map_kind == "trigonometric":
        reps = int(rng.integers(1, 4))
        fr = rng.uniform(0.5, 3.0)
        for _ in range(reps):
            p = rng.permutation(m)
            g = rng.choice(["sin", "cos", "mix"])
            a = rng.uniform(0.2, 1.0)
            if g == "sin":
                blocks.append(a * np.sin(2 * np.pi * fr * z[:, p]))
            elif g == "cos":
                blocks.append(a * np.cos(2 * np.pi * fr * z[:, p]))
            else:
                blocks.append(a * z * np.cos(2 * np.pi * fr * z[:, p]))
    elif map_kind == "gp_field":
        # Smooth random field drawn from a Gaussian process through random features.
        zs = (z - z.mean(0)) / (z.std(0).mean() + 1e-12)
        d_out = int(rng.integers(2 * m + 2, min(6 * m + 24, 480) + 1))
        if gp_scale == "sqrt":
            ell = np.exp(rng.uniform(np.log(0.35), np.log(1.5))) * np.sqrt(m)
        else:
            ell = np.exp(rng.uniform(np.log(0.6), np.log(3.0)))
        w = rng.standard_normal((m, d_out)) / ell
        field = np.cos(zs @ w + rng.uniform(0, 2 * np.pi, d_out)) * np.sqrt(2.0 / d_out) * np.sqrt(m)
        lin = 0.0 if rng.random() < 0.5 else rng.uniform(0.2, 1.0)
        blocks = ([lin * zs] if lin > 0 else []) + [field]
    x = np.concatenate(blocks, axis=1)

    extra = int(rng.integers(0, 3 * m + 2)) if map_kind == "flat_padded" else (int(rng.integers(0, max(2, m))) if rng.random() < 0.7 else 0)
    if extra:
        x = np.concatenate([x, np.zeros((n, extra))], axis=1)
    big_d = x.shape[1]

    eta = 0.0
    if noise is None:
        noise = rng.random() < noise_prob
    if noise:
        s = x[rng.choice(n, min(n, 200), replace=False)]
        dd = np.sqrt(np.maximum(((s[:, None, :] - s[None, :, :]) ** 2).sum(-1), 0))
        np.fill_diagonal(dd, np.inf)
        nn1 = np.median(dd.min(axis=1))
        eta = rng.uniform(0.0, noise_max) if noise is True else float(noise)
        x = x + rng.standard_normal(x.shape) * eta * nn1 / np.sqrt(big_d)
    return x, d, dict(N=n, D=big_d, latent=kind, map=map_kind, stretch=stretch, noise=eta)

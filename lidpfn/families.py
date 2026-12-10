"""Manifold families and densities that do not appear in the synthetic prior, and two chaotic attractors."""
import numpy as np
from scipy.integrate import solve_ivp


def rotate_into(x, dim, rng):
    """Pad with zero coordinates up to dim and apply a random rotation."""
    q, _ = np.linalg.qr(rng.standard_normal((dim, dim)))
    xp = np.zeros((x.shape[0], dim))
    xp[:, :x.shape[1]] = x
    return xp @ q.T


def flat_torus(n, d, rng):
    th = rng.uniform(0, 2 * np.pi, (n, d))
    return np.concatenate([np.cos(th), np.sin(th)], 1)


def sphere(n, a, rng):
    g = rng.standard_normal((n, a + 1))
    return g / np.linalg.norm(g, axis=1, keepdims=True)


def sphere_product(n, a, b, rng):
    return np.concatenate([sphere(n, a, rng), sphere(n, b, rng)], 1)


def rotation_group(n, m, rng):
    """Haar-distributed rotations SO(m), described by their matrix entries."""
    out = np.empty((n, m * m))
    for i in range(n):
        q, r = np.linalg.qr(rng.standard_normal((m, m)))
        q = q * np.sign(np.diag(r))
        if np.linalg.det(q) < 0:
            q[:, 0] = -q[:, 0]
        out[i] = q.ravel()
    return out


def grassmannian(n, k, m, rng):
    """Uniform k-dimensional subspaces of R^m, described by the entries of their projection matrices."""
    out = np.empty((n, m * m))
    for i in range(n):
        q, _ = np.linalg.qr(rng.standard_normal((m, k)))
        out[i] = (q @ q.T).ravel()
    return out


def hyperbolic(n, d, radius, rng):
    """Uniform hyperbolic measure in a geodesic ball, hyperboloid model in R^(d+1)."""
    rs = np.linspace(0, radius, 20001)
    cdf = np.cumsum(np.sinh(rs) ** (d - 1))
    cdf /= cdf[-1]
    r = np.interp(rng.random(n), cdf, rs)
    u = sphere(n, d - 1, rng)
    return np.concatenate([np.cosh(r)[:, None], np.sinh(r)[:, None] * u], 1)


def student_t(n, d, dof, rng):
    g = rng.chisquare(dof, n) / dof
    return rng.standard_normal((n, d)) / np.sqrt(g)[:, None]


def skewed_beta_cube(n, d, rng, a=10.0, b=0.5):
    return rng.beta(a, b, (n, d))


def power_law_ball(n, d, rng, p=3.0):
    return sphere(n, d - 1, rng) * (rng.random(n) ** (p / d))[:, None]


def lorenz(n, rng, dt=0.05, transient=2000, step=10):
    f = lambda t, x: [10 * (x[1] - x[0]), x[0] * (28 - x[2]) - x[1], x[0] * x[1] - 8 / 3 * x[2]]
    m = transient + n * step
    t = np.arange(m) * dt
    s = solve_ivp(f, (0, t[-1]), rng.normal(0, 1, 3) + [1, 1, 20], t_eval=t, rtol=1e-9, atol=1e-9)
    return s.y.T[transient::step][:n]


def henon(n, rng, transient=1000, step=7):
    x, y = rng.uniform(-0.1, 0.1, 2)
    pts = []
    for i in range(transient + n * step):
        x, y = 1 - 1.4 * x * x + y, 0.3 * x
        if i >= transient and (i - transient) % step == 0:
            pts.append((x, y))
    return np.array(pts[:n])


def unseen_set(n=2500):
    """(family, dimension, generator) triples; the attractors carry their correlation dimension."""
    fam = []
    fam += [("Flat torus", d, (lambda d: lambda rng: flat_torus(n, d, rng))(d)) for d in (2, 5, 10, 20)]
    fam += [("Sphere product", 2 * a, (lambda a: lambda rng: sphere_product(n, a, a, rng))(a)) for a in (2, 5, 10)]
    fam += [("Rotation group", m * (m - 1) // 2, (lambda m: lambda rng: rotation_group(n, m, rng))(m)) for m in (3, 4, 5, 6)]
    fam += [("Grassmannian", k * (m - k), (lambda k, m: lambda rng: grassmannian(n, k, m, rng))(k, m))
            for k, m in ((2, 4), (2, 6), (3, 7), (3, 8))]
    fam += [("Hyperbolic", d, (lambda d: lambda rng: rotate_into(hyperbolic(n, d, 2.5, rng), 2 * d + 2, rng))(d)) for d in (3, 6, 12)]
    fam += [("Student-t, 1 dof", d, (lambda d: lambda rng: rotate_into(student_t(n, d, 1, rng), 2 * d, rng))(d)) for d in (5, 10, 20)]
    fam += [("Student-t, 3 dof", d, (lambda d: lambda rng: rotate_into(student_t(n, d, 3, rng), 2 * d, rng))(d)) for d in (5, 10, 20)]
    fam += [("Skewed beta cube", d, (lambda d: lambda rng: rotate_into(skewed_beta_cube(n, d, rng), 2 * d, rng))(d)) for d in (5, 10, 20)]
    fam += [("Power-law ball", d, (lambda d: lambda rng: rotate_into(power_law_ball(n, d, rng), 2 * d, rng))(d)) for d in (5, 10, 20)]
    fam += [("Lorenz attractor", 2.05, lambda rng: lorenz(n, rng)), ("Henon map", 1.21, lambda rng: henon(n, rng))]
    return fam

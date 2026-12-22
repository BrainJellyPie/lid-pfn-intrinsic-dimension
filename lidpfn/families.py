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


def further_unseen_set(n=2500):
    """The same nine families at further dimensions up to 12."""
    fam = [("Flat torus", d, (lambda d: lambda rng: flat_torus(n, d, rng))(d)) for d in (3, 4, 6, 8, 12)]
    fam += [("Sphere product", 2 * a, (lambda a: lambda rng: sphere_product(n, a, a, rng))(a)) for a in (3, 4, 6)]
    fam += [("Grassmannian", k * (m - k), (lambda k, m: lambda rng: grassmannian(n, k, m, rng))(k, m))
            for k, m in ((1, 6), (2, 5), (3, 6), (2, 7))]
    fam += [("Hyperbolic", d, (lambda d: lambda rng: rotate_into(hyperbolic(n, d, 2.5, rng), 2 * d + 2, rng))(d)) for d in (4, 5, 8, 10)]
    fam += [("Student-t, 1 dof", d, (lambda d: lambda rng: rotate_into(student_t(n, d, 1, rng), 2 * d, rng))(d)) for d in (3, 8, 12)]
    fam += [("Student-t, 3 dof", d, (lambda d: lambda rng: rotate_into(student_t(n, d, 3, rng), 2 * d, rng))(d)) for d in (3, 8, 12)]
    fam += [("Skewed beta cube", d, (lambda d: lambda rng: rotate_into(skewed_beta_cube(n, d, rng), 2 * d, rng))(d)) for d in (3, 8, 12)]
    fam += [("Power-law ball", d, (lambda d: lambda rng: rotate_into(power_law_ball(n, d, rng), 2 * d, rng))(d)) for d in (3, 8, 12)]
    return fam


# ---------------------------------------------------------------- training and test manifolds of the leave-one-family-out test
FAMILIES = ["Flat torus", "Sphere product", "Rotation group", "Grassmannian", "Hyperbolic", "Student-t", "Skewed beta cube",
            "Power-law ball"]
_SUBSPACES = [(k, m) for m in range(3, 15) for k in range(1, m // 2 + 1) if 2 <= k * (m - k) <= 40]


def _orthogonal(n, m, k, rng):
    q, r = np.linalg.qr(rng.standard_normal((n, m, k)))
    return q * np.sign(np.einsum("nii->ni", r))[:, None, :]


def rotations(n, m, rng):
    q = _orthogonal(n, m, m, rng)
    q[np.linalg.det(q) < 0, :, 0] *= -1
    return q.reshape(n, -1)


def subspaces(n, k, m, rng):
    q = _orthogonal(n, m, k, rng)
    return np.einsum("nik,njk->nij", q, q).reshape(n, -1)


def random_member(family, n, rng):
    """A manifold of the family with random dimension between 2 and 40 and random parameters; returns points and dimension."""
    d = int(rng.integers(2, 41))
    if family == "Flat torus":
        return flat_torus(n, d, rng), d
    if family == "Sphere product":
        a = int(rng.integers(1, d))
        return sphere_product(n, a, d - a, rng), d
    if family == "Rotation group":
        m = int(rng.integers(3, 10))
        return rotations(n, m, rng), m * (m - 1) // 2
    if family == "Grassmannian":
        k, m = _SUBSPACES[int(rng.integers(len(_SUBSPACES)))]
        return subspaces(n, k, m, rng), k * (m - k)
    if family == "Hyperbolic":
        return rotate_into(hyperbolic(n, d, rng.uniform(1, 3), rng), 2 * d + 2, rng), d
    if family == "Student-t":
        return rotate_into(student_t(n, d, rng.uniform(1, 6), rng), 2 * d, rng), d
    if family == "Skewed beta cube":
        a, b = np.exp(rng.uniform(np.log(3), np.log(12))), rng.uniform(0.4, 1)
        return rotate_into(rng.beta(a, b, (n, d)), 2 * d, rng), d
    return rotate_into(power_law_ball(n, d, rng, p=rng.uniform(2, 5)), 2 * d, rng), d


def high_dimensional_set(n=2500):
    """The eight families at dimensions between 16 and 32."""
    fam = []
    for d in (16, 24, 32):
        fam += [("Flat torus", d, lambda r, d=d: flat_torus(n, d, r)),
                ("Sphere product", d, lambda r, d=d: sphere_product(n, d // 2, d // 2, r)),
                ("Hyperbolic", d, lambda r, d=d: rotate_into(hyperbolic(n, d, 2.5, r), 2 * d + 2, r)),
                ("Student-t, 1 dof", d, lambda r, d=d: rotate_into(student_t(n, d, 1, r), 2 * d, r)),
                ("Student-t, 3 dof", d, lambda r, d=d: rotate_into(student_t(n, d, 3, r), 2 * d, r)),
                ("Skewed beta cube", d, lambda r, d=d: rotate_into(skewed_beta_cube(n, d, r), 2 * d, r)),
                ("Power-law ball", d, lambda r, d=d: rotate_into(power_law_ball(n, d, r), 2 * d, r))]
    fam += [("Rotation group", m * (m - 1) // 2, lambda r, m=m: rotations(n, m, r)) for m in (7, 8)]
    fam += [("Grassmannian", k * (m - k), lambda r, k=k, m=m: subspaces(n, k, m, r)) for k, m in ((4, 8), (4, 10), (5, 11))]
    return fam

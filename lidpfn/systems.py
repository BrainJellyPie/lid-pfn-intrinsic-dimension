"""Physical, molecular and neural systems with a known number of degrees of freedom, observed through many measured variables."""
import numpy as np
from numba import njit


# ---------------------------------------------------------------- pendulums in pairs of video frames
def pendulum_acceleration(th, om, g):
    """Angular accelerations of a chain of equal point masses on massless links; the total length is 1."""
    m = th.shape[1]
    length = 1.0 / m
    i = np.arange(m)
    mass = m - np.maximum(i[:, None], i[None, :])
    diff = th[:, :, None] - th[:, None, :]
    lhs = mass * np.cos(diff)
    rhs = -np.einsum("nij,nj->ni", mass * np.sin(diff), om ** 2) - g / length * (m - i) * np.sin(th)
    return np.linalg.solve(lhs, rhs[..., None])[..., 0]


def pendulum_flow(th, om, duration, g=1.0, dt=0.005):
    """Fourth-order Runge-Kutta integration of all initial conditions at once."""
    steps = max(1, int(round(duration / dt)))
    h = duration / steps
    for _ in range(steps):
        k1t, k1o = om, pendulum_acceleration(th, om, g)
        k2t, k2o = om + h / 2 * k1o, pendulum_acceleration(th + h / 2 * k1t, om + h / 2 * k1o, g)
        k3t, k3o = om + h / 2 * k2o, pendulum_acceleration(th + h / 2 * k2t, om + h / 2 * k2o, g)
        k4t, k4o = om + h * k3o, pendulum_acceleration(th + h * k3t, om + h * k3o, g)
        th = th + h / 6 * (k1t + 2 * k2t + 2 * k3t + k4t)
        om = om + h / 6 * (k1o + 2 * k2o + 2 * k3o + k4o)
    return th, om


def pendulum_frame(th, size=24, width=0.12):
    """Grayscale image of the masses, each drawn as a Gaussian spot."""
    m = th.shape[1]
    x, y = np.cumsum(np.sin(th), 1) / m, -np.cumsum(np.cos(th), 1) / m
    grid = np.linspace(-1.2, 1.2, size)
    gx = np.exp(-(grid[None, None, :] - x[:, :, None]) ** 2 / (2 * width ** 2))
    gy = np.exp(-(grid[None, None, :] - y[:, :, None]) ** 2 / (2 * width ** 2))
    return np.einsum("nmi,nmj->nij", gy, gx).reshape(len(th), -1)


def pendulum(n, links, rng, start=2.0, interval=0.4):
    """State: one angle and one angular velocity per link. Measurement: two frames separated by a short interval."""
    th, om = rng.uniform(-np.pi / 2, np.pi / 2, (n, links)), rng.normal(0, 1, (n, links))
    th, om = pendulum_flow(th, om, start)
    later, _ = pendulum_flow(th, om, interval)
    return np.concatenate([pendulum_frame(th), pendulum_frame(later)], 1)


# ---------------------------------------------------------------- Toda lattice
@njit
def _toda_flow(q, p, gaps, dt):
    """Fourth-order symplectic integration; returns the state after each number of steps in gaps."""
    m = len(q)
    c = 1 / (2 - 2 ** (1 / 3))
    weights = (c, 1 - 2 * c, c)
    out = np.empty((len(gaps), 2 * m))
    bond = np.empty(m)
    for g in range(len(gaps)):
        for _ in range(gaps[g]):
            for w in weights:
                for half in range(2):
                    for i in range(m):
                        bond[i] = np.exp(q[i] - q[(i + 1) % m])
                    for i in range(m):
                        p[i] += 0.5 * w * dt * (bond[i - 1] - bond[i])
                    if half == 0:
                        for i in range(m):
                            q[i] += w * dt * p[i]
        out[g, :m], out[g, m:] = q, p
    return out


def toda_lattice(n, particles, rng, dt=0.05, gap=(10.0, 100.0), transient=100.0):
    """One long trajectory of the periodic Toda lattice at rest as a whole.

    Its conserved quantities confine the trajectory to a torus of dimension particles - 1. The times between
    observations are random and long, so that neighboring points are close on the torus and not only in time.
    Measurement: relative positions and momenta of all particles.
    """
    p = rng.normal(0, 1, particles)
    p -= p.mean()
    q = rng.normal(0, 0.5, particles)
    q -= q.mean()
    gaps = np.r_[transient, rng.uniform(gap[0], gap[1], n)]
    return _toda_flow(q, p, np.round(gaps / dt).astype(np.int64), dt)[1:]


def toda_recording(states, particles, step, rng, transient=2000):
    """States of one trajectory at equal time steps, after a start phase of the given number of integration steps."""
    p = rng.normal(0, 1, particles)
    p -= p.mean()
    q = rng.normal(0, 0.5, particles)
    q -= q.mean()
    return _toda_flow(q, p, np.r_[transient, np.full(states - 1, int(round(step / 0.05)))].astype(np.int64), 0.05)


def toda_random_times(n, particles, length, rng, transient=2000, dt=0.05):
    """States of one trajectory at n random times within a recording of the given length."""
    p = rng.normal(0, 1, particles)
    p -= p.mean()
    q = rng.normal(0, 0.5, particles)
    q -= q.mean()
    t = np.sort(rng.choice(int(length / dt), n, replace=False))
    return _toda_flow(q, p, np.r_[transient + t[0], np.diff(t)].astype(np.int64), dt)


@njit
def _lorenz_flow(u, steps, records, dt):
    """Fourth-order Runge-Kutta integration of the Lorenz system; one state after every group of steps."""
    out = np.empty((records, 3))

    def field(a):
        return np.array([10 * (a[1] - a[0]), a[0] * (28 - a[2]) - a[1], a[0] * a[1] - 8 / 3 * a[2]])

    for r in range(records):
        for _ in range(steps):
            k1 = field(u)
            k2 = field(u + dt / 2 * k1)
            k3 = field(u + dt / 2 * k2)
            k4 = field(u + dt * k3)
            u = u + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        out[r] = u
    return out


def lorenz_recording(states, step, rng, transient=100.0, dt=0.002):
    """States of one trajectory of the Lorenz system at equal time steps."""
    start = _lorenz_flow(rng.normal(0, 1, 3) + np.array([1.0, 1.0, 20.0]), int(round(transient / dt)), 1, dt)[0]
    return _lorenz_flow(start, int(round(step / dt)), states, dt)


# ---------------------------------------------------------------- nonlinear oscillator chains at fixed energy
def oscillator_states(n, masses, ring, rng, sweeps=3000, step=0.35, energy_range=(1.0, 1.0), drift=0.0):
    """Microcanonical states of masses joined by springs with energy r^2/2 + r^4/4 per bond.

    The energy per mass is 1 in the frame of the center of mass; with a range, every state has its own energy.
    drift: standard deviation of the common momentum per mass that is added on a ring.

    The displacements are drawn with Metropolis steps from the density (E - V)^(m/2 - 1), where m is the number of
    momentum directions, and the momenta uniformly on the sphere of the remaining kinetic energy.
    """
    energy = masses * (rng.uniform(*energy_range, n) if energy_range[1] > energy_range[0] else np.full(n, float(energy_range[0])))

    def bonds(q):
        if ring:
            return np.roll(q, -1, 1) - q
        z = np.zeros((len(q), 1))
        return np.diff(np.concatenate([z, q, z], 1), axis=1)

    def potential(q):
        r = bonds(q)
        return (r ** 2 / 2 + r ** 4 / 4).sum(1)

    m = masses - 1 if ring else masses
    q, v = np.zeros((n, masses)), np.zeros(n)
    for _ in range(sweeps):
        prop = q + step * rng.standard_normal(q.shape)
        if ring:
            prop -= prop.mean(1, keepdims=True)
        w = potential(prop)
        room = np.maximum(energy - w, 1e-300)
        accept = (w < energy) & (np.log(rng.random(n)) < (m / 2 - 1) * (np.log(room) - np.log(energy - v)))
        q[accept], v[accept] = prop[accept], w[accept]
    p = rng.standard_normal((n, masses))
    if ring:
        p -= p.mean(1, keepdims=True)
    p *= (np.sqrt(2 * (energy - v)) / np.linalg.norm(p, axis=1))[:, None]
    if drift:
        p += drift * rng.standard_normal((n, 1))
    return bonds(q), p


def oscillator_chain(n, masses, ring, rng, **ensemble):
    """Dimension 2 masses - 1 with fixed ends (energy is conserved), 2 masses - 3 on a ring (also momentum and center of mass).

    Measurement: length and force of every spring and momentum of every mass.
    """
    r, p = oscillator_states(n, masses, ring, rng, **ensemble)
    return np.concatenate([r, r + r ** 3, p], 1)


@njit
def _oscillator_flow(q, p, gaps, dt, ring):
    """Fourth-order symplectic integration of the oscillators; returns the state after each number of steps in gaps."""
    m = len(q)
    c = 1 / (2 - 2 ** (1 / 3))
    weights = (c, 1 - 2 * c, c)
    out = np.empty((len(gaps), 2 * m))
    springs = m if ring else m + 1
    force = np.empty(springs)
    for g in range(len(gaps)):
        for _ in range(gaps[g]):
            for w in weights:
                for half in range(2):
                    for i in range(springs):
                        if ring:
                            r = q[(i + 1) % m] - q[i]
                        else:
                            r = (q[i] if i < m else 0.0) - (q[i - 1] if i > 0 else 0.0)
                        force[i] = r + r ** 3
                    for i in range(m):
                        p[i] += 0.5 * w * dt * ((force[i] - force[i - 1]) if ring else (force[i + 1] - force[i]))
                    if half == 0:
                        for i in range(m):
                            q[i] += w * dt * p[i]
        out[g, :m], out[g, m:] = q, p
    return out


def oscillator_trajectory(n, masses, ring, rng, dt=0.02, gap=(10.0, 100.0), transient=100.0):
    """States of one trajectory at random times, with the measurements of oscillator_chain."""
    r, p = oscillator_states(1, masses, ring, rng)
    if ring:
        q = np.r_[0, np.cumsum(r[0])[:-1]]
        q = q - q.mean()
    else:
        q = np.cumsum(r[0])[:masses]
    gaps = np.round(np.r_[transient, rng.uniform(gap[0], gap[1], n)] / dt).astype(np.int64)
    z = _oscillator_flow(q.copy(), p[0].copy(), gaps, dt, ring)[1:]
    q, p = z[:, :masses], z[:, masses:]
    if ring:
        r = np.roll(q, -1, 1) - q
    else:
        ends = np.zeros((n, 1))
        r = np.diff(np.concatenate([ends, q, ends], 1), axis=1)
    return np.concatenate([r, r + r ** 3, p], 1)


# ---------------------------------------------------------------- solitons of the Korteweg-de Vries equation
def kdv_solitons(n, solitons, rng, points=128, half_width=25.0):
    """State: amplitude and position of every soliton. Measurement: the wave on a regular grid."""
    kappa = rng.uniform(0.5, 1.5, (n, solitons))
    shift = rng.uniform(-10, 10, (n, solitons))
    return kdv_wave(kappa, shift, np.linspace(-half_width, half_width, points))


def kdv_wave(kappa, shift, x):
    """Second logarithmic derivative of the tau function, a sum of positive terms over all signs of the solitons.

    With signs of +1 and -1, the shifts caused by the interaction are divided equally between both sides.
    """
    m = kappa.shape[1]
    signs = np.array([[1 - 2 * ((k >> i) & 1) for i in range(m)] for k in range(2 ** m)], float)
    const = np.zeros((len(kappa), 2 ** m))
    for a in range(m):
        for b in range(a):
            const += np.log(np.abs(kappa[:, [a]] - signs[:, a] * signs[:, b] * kappa[:, [b]]))
    slope = kappa @ signs.T
    out = np.empty((len(kappa), len(x)))
    for j, xj in enumerate(x):
        e = const + (kappa * (xj - shift)) @ signs.T
        w = np.exp(e - e.max(1, keepdims=True))
        w /= w.sum(1, keepdims=True)
        mean = (w * slope).sum(1)
        out[:, j] = 2 * (w * (slope - mean[:, None]) ** 2).sum(1)
    return out


# ---------------------------------------------------------------- point vortices
def vortex_flow(n, vortices, rng, sensors=8, core=0.35):
    """State: the two coordinates of every vortex. Measurement: both velocity components at a grid of sensors."""
    pos = rng.uniform(-1, 1, (n, vortices, 2))
    strength = np.where(np.arange(vortices) % 2 == 0, 1.0, -1.0) * (1 + 0.15 * np.arange(vortices))
    g = np.linspace(-1.2, 1.2, sensors)
    grid = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
    d = grid[None, None] - pos[:, :, None]
    r2 = (d ** 2).sum(-1) + core ** 2
    u = (-strength[None, :, None] * d[..., 1] / r2).sum(1)
    v = (strength[None, :, None] * d[..., 0] / r2).sum(1)
    return np.concatenate([u, v], 1)


# ---------------------------------------------------------------- neural population
def neural_population(n, latent, rng, neurons=100):
    """State: latent variables. Measurement: firing rates of neurons with sigmoidal tuning to their combinations."""
    z = rng.standard_normal((n, latent))
    w = rng.standard_normal((neurons, latent))
    w *= 2 / np.linalg.norm(w, axis=1, keepdims=True)
    return 1 / (1 + np.exp(-(z @ w.T + rng.normal(0, 1, neurons))))


# (head-direction rings, grid-cell modules, place maps) and the number of variables they encode
NEURAL_MODULES = {1: (1, 0, 0), 2: (0, 1, 0), 3: (1, 1, 0), 4: (0, 2, 0), 5: (1, 2, 0), 7: (1, 2, 1), 9: (1, 3, 1), 11: (1, 4, 1)}


def neural_modules(n, encoded, rng, cells=60):
    """State: head direction, the two phases of every grid module and the position in a place map.

    Measurement: firing rates of 60 cells of each kind.
    """
    rings, grids, places = NEURAL_MODULES[encoded]
    out = []
    for _ in range(rings):
        th, c = rng.uniform(0, 2 * np.pi, (n, 1)), rng.uniform(0, 2 * np.pi, cells)
        out.append(np.exp(2 * (np.cos(th - c) - 1)))
    for _ in range(grids):
        ph, c = rng.uniform(0, 2 * np.pi, (n, 2, 1)), rng.uniform(0, 2 * np.pi, (2, cells))
        a, b = ph[:, 0] - c[0], ph[:, 1] - c[1]
        out.append(np.exp(0.8 * (np.cos(a) + np.cos(b) + np.cos(a + b) - 3)))
    for _ in range(places):
        x, c = rng.random((n, 2, 1)), rng.random((2, cells))
        out.append(np.exp(-((x[:, 0] - c[0]) ** 2 + (x[:, 1] - c[1]) ** 2) / (2 * 0.2 ** 2)))
    return np.concatenate(out, 1)


def cells_of_one_animal(n, modules, heading, rng, cells=60):
    """Firing rates of grid cells of several modules, place cells and, with heading, head-direction cells.

    All cells follow the same position (two variables) and heading (one variable) for every number of modules.
    """
    position = rng.random((n, 2))
    out = []
    if heading:
        th, c = rng.uniform(0, 2 * np.pi, (n, 1)), rng.uniform(0, 2 * np.pi, cells)
        out.append(np.exp(2 * (np.cos(th - c) - 1)))
    for k in range(modules):
        orientation, spacing = rng.uniform(0, np.pi / 3), 0.35 * 1.4 ** k
        phase = rng.uniform(0, 2 * np.pi, (2, cells))
        wave = [4 * np.pi / np.sqrt(3) / spacing * np.array([np.cos(orientation + t), np.sin(orientation + t)]) for t in (0, 2 * np.pi / 3)]
        a, b = (position @ wave[0])[:, None] - phase[0], (position @ wave[1])[:, None] - phase[1]
        out.append(np.exp(0.8 * (np.cos(a) + np.cos(b) + np.cos(a + b) - 3)))
    c = rng.random((2, cells))
    out.append(np.exp(-((position[:, :1] - c[0]) ** 2 + (position[:, 1:] - c[1]) ** 2) / (2 * 0.2 ** 2)))
    return np.concatenate(out, 1)


# ---------------------------------------------------------------- chain molecule
def chain_molecule(n, torsions, rng, bond=1.0, angle=np.deg2rad(110.0)):
    """State: one torsion angle per rotatable bond. Measurement: all distances between the atoms."""
    phi = rng.uniform(-np.pi, np.pi, (n, torsions))
    return chain_distances(phi, bond, angle)


def chain_distances(phi, bond=1.0, angle=np.deg2rad(110.0)):
    n, torsions = phi.shape
    a, b = np.zeros((n, 3)), np.tile([bond, 0, 0], (n, 1)).astype(float)
    c = b + bond * np.array([-np.cos(angle), np.sin(angle), 0])
    atoms = [a, b, c]
    for j in range(torsions):
        a, b, c = atoms[-3:]
        bc = (c - b) / np.linalg.norm(c - b, axis=1, keepdims=True)
        nv = np.cross(b - a, bc)
        nv /= np.linalg.norm(nv, axis=1, keepdims=True)
        m = np.cross(nv, bc)
        step = (-bond * np.cos(angle) * bc + bond * np.sin(angle) * (np.cos(phi[:, j])[:, None] * m + np.sin(phi[:, j])[:, None] * nv))
        atoms.append(c + step)
    x = np.stack(atoms, 1)
    i, j = np.triu_indices(x.shape[1], 1)
    return np.linalg.norm(x[:, i] - x[:, j], axis=2)


EVEN = (2, 4, 6, 8, 10, 12)
ODD = (3, 5, 7, 9, 11)
SYSTEMS = {                       # generator and the dimensions tested
    "Pendulum video": (lambda n, d, rng: pendulum(n, d // 2, rng), EVEN),
    "Toda lattice": (lambda n, d, rng: toda_lattice(n, d + 1, rng), EVEN),
    "Oscillator chain": (lambda n, d, rng: oscillator_chain(n, (d + 1) // 2, False, rng), ODD),
    "Oscillator ring": (lambda n, d, rng: oscillator_chain(n, (d + 3) // 2, True, rng), ODD),
    "Soliton waves": (lambda n, d, rng: kdv_solitons(n, d // 2, rng), EVEN),
    "Vortex flow": (lambda n, d, rng: vortex_flow(n, d // 2, rng), EVEN),
    "Neural population": (lambda n, d, rng: neural_population(n, d, rng), EVEN),
    "Neural modules": (lambda n, d, rng: neural_modules(n, d, rng), tuple(NEURAL_MODULES)),
    "Chain molecule": (lambda n, d, rng: chain_molecule(n, d, rng), EVEN),
}


def add_sensor_noise(x, fraction, rng):
    """Gaussian noise in every variable; its standard deviation is a fraction of the root-mean-square spread of the variables."""
    return x + fraction * np.sqrt(x.var(0).mean()) * rng.standard_normal(x.shape)

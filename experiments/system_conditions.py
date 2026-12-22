"""Further properties of the simulated systems.

Part 1: condition number of the map from the state variables, each divided by its standard deviation, to the measurements.
Part 2: pendulum video with half the time between the two frames.
Part 3: the systems with 10,000 states.
"""
import numpy as np
import pandas as pd

from common import parser, path, save, load_model
from system_variants import NAMES, evaluate, report
from lidpfn.systems import (SYSTEMS, pendulum, pendulum_flow, pendulum_frame, kdv_wave, chain_distances)
from sample_size_and_noise import replicate_estimates

DIMENSIONS = (2, 4, 6, 8, 10, 12)


def pendulum_measurement(z, interval=0.4):
    m = z.shape[1] // 2
    later, _ = pendulum_flow(z[:, :m], z[:, m:], interval)
    return np.concatenate([pendulum_frame(z[:, :m]), pendulum_frame(later)], 1)


def vortex_measurement(z, sensors=8, core=0.35):
    m = z.shape[1] // 2
    pos = z.reshape(len(z), m, 2)
    strength = np.where(np.arange(m) % 2 == 0, 1.0, -1.0) * (1 + 0.15 * np.arange(m))
    g = np.linspace(-1.2, 1.2, sensors)
    d = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)[None, None] - pos[:, :, None]
    r2 = (d ** 2).sum(-1) + core ** 2
    return np.concatenate([(-strength[None, :, None] * d[..., 1] / r2).sum(1), (strength[None, :, None] * d[..., 0] / r2).sum(1)], 1)


def states_and_measurement(system, d, n, rng):
    m = d // 2
    if system == "Pendulum video":
        th, om = rng.uniform(-np.pi / 2, np.pi / 2, (n, m)), rng.normal(0, 1, (n, m))
        return np.concatenate(pendulum_flow(th, om, 2.0), 1), pendulum_measurement
    if system == "Soliton waves":
        x = np.linspace(-25, 25, 128)
        return np.c_[rng.uniform(0.5, 1.5, (n, m)), rng.uniform(-10, 10, (n, m))], lambda z: kdv_wave(z[:, :m], z[:, m:], x)
    if system == "Vortex flow":
        return rng.uniform(-1, 1, (n, d)), vortex_measurement
    if system == "Neural population":
        w = rng.standard_normal((100, d))
        w *= 2 / np.linalg.norm(w, axis=1, keepdims=True)
        b = rng.normal(0, 1, 100)
        return rng.standard_normal((n, d)), lambda z: 1 / (1 + np.exp(-(z @ w.T + b)))
    return rng.uniform(-np.pi, np.pi, (n, d)), chain_distances


def condition_numbers(system, d, n):
    z, f = states_and_measurement(system, d, n, np.random.default_rng([11, d, len(system)]))
    sd = states_and_measurement(system, d, 4000, np.random.default_rng(1))[0].std(axis=0)
    columns = []
    for i in range(z.shape[1]):
        step = np.zeros(z.shape[1])
        step[i] = 1e-4 * sd[i]
        columns.append((f(z + step) - f(z - step)) / 2e-4)
    s = np.linalg.svd(np.stack(columns, 2), compute_uv=False)
    return s[:, 0] / s[:, -1]


if __name__ == "__main__":
    args = parser(__doc__).parse_args()
    model, q = load_model(args), args.quick
    rows = []
    for system in ("Pendulum video", "Soliton waves", "Vortex flow", "Neural population", "Chain molecule"):
        for d in DIMENSIONS[:2] if q else DIMENSIONS:
            c = condition_numbers(system, d, 20 if q else 200)
            rows.append(dict(system=system, d=d, median=np.median(c), upper_decile=np.quantile(c, 0.9)))
    t = pd.DataFrame(rows)
    t.round(3).to_csv(path(args, "results", "system_condition_numbers.csv"), index=False)
    print(t.pivot(index="system", columns="d", values="median").round(1).to_string(), "\n")

    rows = []
    for s in (401,) if q else (401, 402, 403, 404):
        for links in (1,) if q else range(1, 7):
            x = pendulum(400 if q else 2500, links, np.random.default_rng([s, 0, 2 * links]), interval=0.2)
            rows.append(dict(d=2 * links, sample=s, **evaluate(model, x)))
    report(rows, ["d"], path(args, "results", "pendulum_half_interval.csv"))
    out = {"half interval": rows}

    rows, n = [], 1000 if q else 10000
    for j, (name, (gen, dims)) in enumerate(SYSTEMS.items()):
        for d in dims[:1] if q else dims:
            x = gen(n, d, np.random.default_rng([401, j, d, 2]))
            r = model.estimate(x, seed=401)
            rows.append(dict(system=name, d=d, lower=r["lower"], upper=r["upper"], **{"LID-PFN": r["estimate"]}, **replicate_estimates(x)))
        print(name, flush=True)
    report(rows, ["system"], path(args, "results", "systems_10000_states.csv"))
    out["10,000 states"] = rows
    save(out, path(args, "results", "system_conditions.pkl"))

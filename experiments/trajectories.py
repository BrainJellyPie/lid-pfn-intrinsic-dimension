"""States recorded along single trajectories.

Part 1: oscillator chains and rings, recorded at long random intervals.
Part 2: Toda lattice at random times within recordings of different length.
Part 3: Toda lattice and Lorenz system at equal time steps, without neighbors that are close in time.
"""
import numpy as np
import pandas as pd
import skdim
from sklearn.metrics import pairwise_distances
from skdim.id._GRIDE import _gride

from common import parser, path, save, load_model, lidpfn_columns
from system_variants import NAMES, STEPS, RECORDING, LORENZ, evaluate, report
from lidpfn.classical_estimators import l2n2_calibration
from lidpfn.metrics import relative_error
from lidpfn.statistics import distance_statistics
from lidpfn.systems import oscillator_trajectory, toda_random_times, toda_recording, lorenz_recording

MASSES = {False: (2, 3, 4, 5, 6), True: (3, 4, 5, 6, 7)}
LENGTHS = (500, 2500, 5000, 7500, 25000, 75000)
WINDOWS = (0.0, 2.0, 10.0, 50.0)


def classical_with_window(x, times, window):
    """Classical estimators computed without the neighbors recorded within the time window."""
    dist = pairwise_distances(x)
    dist[np.abs(times[:, None] - times[None]) <= window] = np.inf
    r = np.maximum(np.sort(np.partition(dist, 19, axis=1)[:, :20], axis=1), 1e-12)
    log_r = np.log(r)
    ratio = log_r[:, 1] - log_r[:, 0]
    slope, offset = l2n2_calibration(len(x))
    return {"TwoNN": float(skdim.id.TwoNN(dist=True).fit(r[:, :2]).dimension_), "GRIDE": float(_gride(r, 4, 8)[0]),
            "MLE": float(1 / np.mean((log_r[:, 19:20] - log_r[:, :19]).mean(axis=1))),
            "L2N2": float(np.exp(slope * np.mean(-np.log(ratio[ratio > 1e-12])) + offset))}


if __name__ == "__main__":
    args = parser(__doc__).parse_args()
    model, q, out = load_model(args), args.quick, {}
    n = 400 if q else 2500

    rows = []
    for s in (751,) if q else range(751, 759):
        for ring, masses in MASSES.items():
            for m in masses[:1] if q else masses:
                x = oscillator_trajectory(n, m, ring, np.random.default_rng([s, int(ring), m]))
                rows.append(dict(system="ring" if ring else "chain", masses=m, sample=s, d=2 * m - 3 if ring else 2 * m - 1, **evaluate(model, x)))
        print("oscillators", s, flush=True)
    out["oscillators"] = rows
    t = pd.DataFrame(rows).groupby(["system", "masses"], sort=False)[["d"] + NAMES + ["lower", "upper"]].agg("mean")
    t.round(3).to_csv(path(args, "results", "single_trajectories.csv"))
    print(t.round(2).to_string(), "\n")

    rows = []
    for s in (901,) if q else (901, 902, 903, 904):
        for length in LENGTHS[:1] if q else LENGTHS:
            for d in (2,) if q else (2, 4, 6, 8):
                rng = np.random.default_rng([s, length, d, 7])
                rows.append(dict(recording=length, d=d, sample=s, **evaluate(model, toda_random_times(n, d + 1, length, rng))))
        print("random times", s, flush=True)
    out["random times"] = rows
    report(rows, ["recording"], path(args, "results", "random_times.csv"))

    rows, length = [], 2000 if q else RECORDING
    for s in (901,) if q else (901, 902, 903, 904):
        for step in STEPS[:1] if q else STEPS:
            for d in (2, LORENZ) if q else (2, 4, 6, 8, LORENZ):
                rng = np.random.default_rng([s, int(10 * step), int(100 * d)])
                x = lorenz_recording(length, step, rng) if d == LORENZ else toda_recording(length, d + 1, step, rng)
                for states, ix in (("consecutive", np.arange(n)), ("random", rng.choice(length, n, replace=False))):
                    for w in WINDOWS[:2] if q else WINDOWS:
                        f3 = np.array([distance_statistics(x[ix], seed=c, times=ix * step, window=w) for c in range(3)])
                        rows.append(dict(system="Lorenz system" if d == LORENZ else "Toda lattice", step=step, states=states, window=w, d=d, sample=s,
                                         **classical_with_window(x[ix], ix * step, w), **lidpfn_columns(model, f3)))
        print("time window", s, flush=True)
    out["time window"] = rows
    t = pd.DataFrame(rows)
    names = ["LID-PFN", "TwoNN", "GRIDE", "MLE", "L2N2"]
    e = pd.concat([t[["system", "states", "step", "window"]], t[names].apply(lambda c: 100 * relative_error(c, t.d))], axis=1)
    e = e.groupby(["system", "states", "step", "window"], sort=False).mean()
    e.round(3).to_csv(path(args, "results", "time_window.csv"))
    print(e.round(1).to_string())
    save(out, path(args, "results", "trajectories.pkl"))

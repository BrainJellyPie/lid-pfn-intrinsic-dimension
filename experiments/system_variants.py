"""Variants of the simulated systems.

Part 1: oscillators with and without fixed energy and momentum, which changes the dimension but not the measured variables.
Part 2: recordings at equal time steps, with consecutive states or random states of a longer recording.
Part 3: cells that follow one position and heading, observed through spike counts.
Part 4: the simulated systems with fewer states.
"""
import itertools
import numpy as np
import pandas as pd

from common import parser, path, save, load_model, lidpfn_columns
from sample_size_and_noise import replicate_estimates
from lidpfn.metrics import relative_error
from lidpfn.model import three_choice_statistics
from lidpfn.systems import SYSTEMS, oscillator_chain, toda_recording, lorenz_recording, cells_of_one_animal

NAMES = ["LID-PFN", "TwoNN", "MiND-ML", "GRIDE", "MLE", "L2N2"]
VARYING = dict(energy_range=(0.5, 1.5))
# system, ring or fixed ends, conserved quantities, arguments of the generator, dimension for m masses
CONSERVATION = [("chain", False, "none", VARYING, lambda m: 2 * m), ("chain", False, "energy", {}, lambda m: 2 * m - 1),
                ("ring", True, "none", dict(drift=1.0, **VARYING), lambda m: 2 * m - 1),
                ("ring", True, "momentum", VARYING, lambda m: 2 * m - 2), ("ring", True, "energy and momentum", {}, lambda m: 2 * m - 3)]
STEPS, RECORDING, LORENZ = (0.2, 1.0, 3.0), 25000, 2.05
PEAK_COUNTS = (30, 100, 300, 1000, 10000)


def evaluate(model, x):
    x = np.unique(x, axis=0)
    return dict(**replicate_estimates(x), **lidpfn_columns(model, three_choice_statistics(x)))


def report(rows, by, filename):
    t = pd.DataFrame(rows)
    t["covered"] = (t.lower <= t.d) & (t.d <= t.upper)
    e = pd.concat([t[by], t[NAMES].apply(lambda c: 100 * relative_error(c, t.d)), t.covered], axis=1).groupby(by, sort=False).mean()
    e.round(3).to_csv(filename)
    print(e.round(2).to_string(), "\n")
    return t


if __name__ == "__main__":
    args = parser(__doc__).parse_args()
    model, q = load_model(args), args.quick
    n, out = 400 if q else 2500, {}

    rows = []
    for m in (3,) if q else (3, 4, 5, 6):
        for i, (system, ring, law, options, dimension) in enumerate(CONSERVATION):
            for s in range(701, 702 if q else 709):
                x = oscillator_chain(n, m, ring, np.random.default_rng([s, i, m]), **options)
                rows.append(dict(system=system, conserved=law, masses=m, sample=s, d=dimension(m), **evaluate(model, x)))
        print("conserved quantities", m, flush=True)
    t = report(rows, ["system", "conserved"], path(args, "results", "conserved_quantities.csv"))
    print("nearest integer equal to d (%)", {e: round(100 * float((t[e].clip(lower=1).round() == t.d).mean()), 1) for e in NAMES})
    mean = t.groupby(["system", "masses", "conserved"])[NAMES + ["d"]].mean().reset_index()
    right = []
    for (_, _, s), g in t.groupby(["system", "masses", "sample"]):
        for a, b in itertools.combinations(range(len(g)), 2):
            u, v = g.iloc[a], g.iloc[b]
            right.append({e: round(abs(u[e] - v[e])) == abs(u.d - v.d) for e in NAMES})
    print("difference between two settings that rounds to the true number (%)", (100 * pd.DataFrame(right).mean()).round(1).to_dict(), "\n")
    out["conserved quantities"] = rows

    rows, length = [], 2000 if q else RECORDING
    for s in (901,) if q else (901, 902, 903, 904):
        for step in STEPS[:1] if q else STEPS:
            for d in (2, LORENZ) if q else (2, 4, 6, 8, LORENZ):
                rng = np.random.default_rng([s, int(10 * step), int(100 * d)])
                x = lorenz_recording(length, step, rng) if d == LORENZ else toda_recording(length, d + 1, step, rng)
                for states, y in (("consecutive", x[:n]), ("random", x[rng.choice(length, n, replace=False)])):
                    rows.append(dict(system="Lorenz attractor" if d == LORENZ else "Toda lattice", step=step, states=states, d=d, sample=s,
                                     **evaluate(model, y)))
        print("equal time steps", s, flush=True)
    report(rows, ["system", "step", "states"], path(args, "results", "equal_time_steps.csv"))
    out["equal time steps"] = rows

    rows = []
    for s in (951,) if q else (951, 952, 953, 954):
        for modules in (1,) if q else (1, 3, 5):
            for heading in (0, 1):
                rng = np.random.default_rng([s, modules, heading])
                rate = cells_of_one_animal(n, modules, heading, rng)
                for count in PEAK_COUNTS + (np.inf,):
                    x = np.sqrt(rate if count == np.inf else rng.poisson(count * rate))
                    rows.append(dict(peak_count=count, modules=modules, heading=heading, d=2 + heading, sample=s, **evaluate(model, x)))
        print("spike counts", s, flush=True)
    report(rows, ["peak_count"], path(args, "results", "spike_counts.csv"))
    out["spike counts"] = rows

    rows = []
    for s in (401,) if q else (401, 402, 403, 404):
        for j, (name, (gen, dims)) in enumerate(SYSTEMS.items()):
            for d in dims[:1] if q else dims:
                x = gen(n, d, np.random.default_rng([s, j, d]))
                order = np.random.default_rng([s, j, d, 1]).permutation(n)
                for size in (300,) if q else (500, 1000):
                    rows.append(dict(system=name, N=size, d=d, sample=s, **evaluate(model, x[order[:size]])))
        print("fewer states", s, flush=True)
    report(rows, ["N", "system"], path(args, "results", "fewer_states.csv"))
    out["fewer states"] = rows
    save(out, path(args, "results", "system_variants.pkl"))

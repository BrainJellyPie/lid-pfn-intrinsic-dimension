"""Prior extended to further shapes and densities.

Part 1: five models trained on the main prior and 5,500 manifolds with periodic coordinates, products of spheres, heavy tails
or skewed densities, tested on all test sets, on the benchmark families at further dimensions and on a grid of departures.
Part 2: models trained on the main prior and on manifolds from all of the eight unseen families but the tested one.
"""
import itertools
import os
import numpy as np
import pandas as pd
import skdim
from sklearn.neighbors import NearestNeighbors

from common import parser, path, save, load, load_manifolds, load_model, DIVISION, BENCH_TEST_SEEDS
from unseen_families import estimates, SEEDS as FAMILY_SAMPLES
from lidpfn.classical_estimators import danco_precomputed
from lidpfn.extended_prior import sample_extended_manifold
from lidpfn.families import FAMILIES, random_member, high_dimensional_set
from lidpfn.metrics import paired_interval
from lidpfn.model import fit_member, model_inputs, three_choice_statistics
from lidpfn.statistics import distance_statistics

EXTENSION_SEEDS, EXTENSION_SIZE, TRAINING = (90000, 90001), 3000, 5500
FAMILY_SEED, FAMILY_SIZE = 80000, 400
SCALABLE = dict(M1_Sphere=lambda d: d + 1, M8_Nonlinear=lambda d: 6 * d, M9_Affine=lambda d: d, M10a_Cubic=lambda d: d + 1,
                M12_Norm=lambda d: d, Mbeta=lambda d: 4 * d, Mn1_Nonlinear=lambda d: 4 * d, Mp1_Paraboloid=lambda d: 3 * (d + 1))


def extension(seed, size):
    rng = np.random.default_rng(seed)
    f, y, kind = [], [], []
    for _ in range(size):
        x, d, info = sample_extended_manifold(rng)
        f.append(distance_statistics(x, seed=0))
        y.append(d)
        kind.append(info["kind"])
    return np.array(f), np.array(y), np.array(kind)


def family_training_set(index, size):
    rng = np.random.default_rng(FAMILY_SEED + index)
    f, y = [], []
    for _ in range(size):
        x, d = random_member(FAMILIES[index], int(np.exp(rng.uniform(np.log(250), np.log(6000)))), rng)
        f.append(distance_statistics(x, seed=0))
        y.append(d)
    return np.array(f), np.array(y)


def departures(n, d, curved, skewed, noisy, rng):
    """Points on a flat cube or on a product of half circles, with uniform or cubed coordinates and with or without noise."""
    u = rng.random((n, d))
    u = u ** 3 if skewed else u
    x = np.concatenate([np.sin(np.pi * u) / np.pi, (1 - np.cos(np.pi * u)) / np.pi], 1) if curved else u
    if noisy:
        r = np.median(NearestNeighbors(n_neighbors=2).fit(x).kneighbors(x)[0][:, 1])
        w = 0.3 * r * np.sqrt(12 / x.shape[1])
        x = x + rng.uniform(-w / 2, w / 2, x.shape)
    return x


def all_estimates(model, x):
    x = np.unique(np.asarray(x, float), axis=0)
    f3 = three_choice_statistics(x)
    return dict(F3=f3, **{"LID-PFN": model.from_statistics(f3)["estimate"], "DANCo, precomputed": danco_precomputed(x)}, **estimates(x))


def further_test_sets(args, model):
    rows = []
    for s in (601,) if args.quick else (601, 602):
        for name, ambient in list(SCALABLE.items())[:2 if args.quick else None]:
            for d in (3, 8) if args.quick else (3, 8, 15, 30, 45, 60):
                x = skdim.datasets.BenchmarkManifolds(random_state=s).generate(name=name, n=300 if args.quick else 2500, dim=ambient(d), d=d, noise=0.0)
                rows.append(dict(data="benchmark families, further dimensions", unit="%s %d" % (name, d), d=d, **all_estimates(model, x)))
    for s in (501,) if args.quick else (501, 502, 503, 504):
        for d in (3,) if args.quick else (3, 8, 16, 32):
            for curved, skewed, noisy, small in itertools.product((0, 1), repeat=4):
                rng = np.random.default_rng([s, d, curved, skewed, noisy, small])
                x = departures(500 if small else 2500, d, curved, skewed, noisy, rng)
                rows.append(dict(data="grid of departures", unit="%d%d%d%d %d" % (curved, skewed, noisy, small, d), d=d, **all_estimates(model, x)))
    for j, (name, d, gen) in enumerate(high_dimensional_set(500 if args.quick else 2500)[:3 if args.quick else None]):
        for s in FAMILY_SAMPLES[:1] if args.quick else FAMILY_SAMPLES:
            rows.append(dict(data="unseen families, d from 16 to 32", unit="%s %d" % (name, d), d=d, family=name,
                             **all_estimates(model, gen(np.random.default_rng([s, j, d])))))
    return rows


def stored_test_sets(args):
    """Statistics and estimates of the test sets of the other scripts."""
    names = ["LID-PFN", "TwoNN", "L2N2", "GeoMLE"]
    rows = []

    def add(label, items, unit):
        for r in items:
            rows.append(dict(data=label, unit=unit(r), d=r["d"], family=r.get("family"), F3=r["F3"], **{e: r.get(e, np.nan) for e in names}))

    files = {"benchmark.pkl": None, "images_balanced.pkl": "balanced images", "images_further_bases.pkl": "further base images",
             "images_original_range.pkl": "original-range images"}
    for fn, label in files.items():
        full = path(args, "results", fn)
        if not os.path.exists(full):
            continue
        data = load(full)
        if label is None:
            add("benchmark", [r for r in data if r["seed"] in BENCH_TEST_SEEDS], lambda r: r["manifold"])
        else:
            add(label, [r for r in data if r["split"] == "test"], lambda r: r["source"] + r["base"])
    reps = [r for r in load(path(args, "results", "replicates.pkl")) if r["setting"] == "noise" and r["sigma"] == 0.05 and "F3" in r]
    add("uniform noise of width 0.05", reps, lambda r: r["manifold"])
    fam = [r for r in load(path(args, "results", "unseen_families.pkl")) if r["family"] not in ("Lorenz attractor", "Henon map")]
    add("unseen families, d up to 12", [r for r in fam if r["d"] <= 12], lambda r: "%s %d" % (r["family"], r["d"]))
    add("unseen families, d from 15 to 20", [r for r in fam if r["d"] > 12], lambda r: "%s %d" % (r["family"], r["d"]))
    add("simulated systems", [r for r in load(path(args, "results", "simulated_systems.pkl")) if r["noise"] == 0], lambda r: "%s %d" % (r["system"], r["d"]))
    return rows


if __name__ == "__main__":
    args = parser(__doc__).parse_args()
    folder = path(args, "training", "")
    tr, va = load_manifolds(folder, DIVISION["train"]), load_manifolds(folder, [DIVISION["stopping"]])
    model = load_model(args)
    tests = stored_test_sets(args) + further_test_sets(args, model)
    save(tests, path(args, "results", "further_test_sets.pkl"))

    # part 1: five models with the extended prior
    parts = [extension(s, 30 if args.quick else EXTENSION_SIZE) for s in EXTENSION_SEEDS]
    f, y, kind = (np.concatenate([p[j] for p in parts]) for j in range(3))
    first = np.arange(len(y)) < (50 if args.quick else TRAINING)
    t = pd.DataFrame(tests)
    c = [model_inputs(f3) for f3 in t.F3]
    for column, keep in (("LID-PFN, extended prior", kind != ""), ("LID-PFN, extended prior without skewed densities", kind != "skewed")):
        a, b = first & keep, ~first & keep
        models = [fit_member(np.r_[tr["F"], f[a]], np.r_[tr["Y"], y[a]], np.r_[va["F"], f[b]], np.r_[va["Y"], y[b]], seed=s)
                  for s in range(1 if args.quick else 5)]
        t[column] = [float(np.exp((anchor + np.mean([g.predict(x) for g in models], axis=0)).mean())) for x, anchor in c]
    names = ["LID-PFN", "LID-PFN, extended prior", "LID-PFN, extended prior without skewed densities", "TwoNN", "L2N2", "GeoMLE", "DANCo, precomputed"]
    err = t[names].apply(lambda v: 100 * (v - t.d).abs() / t.d)
    table = err.groupby(t.data, sort=False).mean()
    table.insert(0, "n", t.groupby("data", sort=False).size())
    for label, g in err.groupby(t.data, sort=False):
        table.loc[label, ["low", "high"]] = paired_interval(g["LID-PFN, extended prior"] - g["LID-PFN"], t.unit[g.index].values)
    table.round(3).to_csv(path(args, "results", "extended_prior.csv"))
    print(table.round(2).to_string())

    grid = t.data == "grid of departures"
    factors = pd.DataFrame([dict(zip(("curved", "skewed", "noisy", "small"), u.split()[0])) for u in t.unit[grid]], index=t.index[grid])
    by_factor = err[grid].groupby([factors.skewed, factors.curved, factors.noisy, factors.small]).mean()
    by_factor.round(3).to_csv(path(args, "results", "grid_of_departures.csv"))
    print(by_factor.round(1).to_string())
    for value, g in err[grid].groupby(factors.skewed):
        print("skewed" if value == "1" else "uniform", g.mean().round(1).to_dict(),
              {e: np.round(paired_interval(g["LID-PFN"] - g[e], t.unit[g.index].values), 2).tolist() for e in ("TwoNN", "L2N2", "GeoMLE")})

    # part 2: one family left out
    sets = [family_training_set(i, 10 if args.quick else FAMILY_SIZE) for i in range(len(FAMILIES))]
    test = t[t.data.str.startswith("unseen families")].copy()
    test["group"] = test.family.str.replace(r", \d dof", "", regex=True)
    rows = []
    for i, family in enumerate(FAMILIES[:2] if args.quick else FAMILIES):
        use = [s for j, s in enumerate(sets) if j != i]
        g = fit_member(np.concatenate([tr["F"]] + [s[0] for s in use]), np.concatenate([tr["Y"]] + [s[1] for s in use]), va["F"], va["Y"], seed=0)
        q = test[test.group == family].copy()
        q["left out"] = [float(np.exp((a + g.predict(x)).mean())) for x, a in (model_inputs(f3) for f3 in q.F3)]
        for label, part in (("d<=12", q[q.d <= 12]), ("d>12", q[q.d > 12])):
            if len(part):
                rows.append(dict(family=family, range=label, n=len(part),
                                 **{e: 100 * ((part[e] - part.d).abs() / part.d).mean() for e in ("LID-PFN", "left out", "TwoNN")}))
        print(family, flush=True)
    out = pd.DataFrame(rows)
    out.round(3).to_csv(path(args, "results", "leave_one_family_out.csv"), index=False)
    print(out.round(2).to_string(index=False))

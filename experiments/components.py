"""Single tree models with one component removed or changed, each trained with five random seeds.

A model trained on a part of the prior is compared with a model trained on a random subset of the full prior of the same size.
Part 1: mean errors of all models on all test sets, over the seeds.
Part 2: errors on the benchmark manifolds related to a distribution of points that is left out of the prior.
Part 3: other regression models with the same input and output.
"""
import os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import parser, path, save, load, load_manifolds, DIVISION, BENCH_TEST_SEEDS
from lidpfn.model import fit_member, model_inputs
from lidpfn.statistics import anchor_log, LOG_ESTIMATES, LOG_N, LOGLOG

SEEDS = range(5)
SIZES = (300, 1000, 3000, 10000)
TWONN = LOG_ESTIMATES[6]            # ratio of the distances to the second and the first neighbor
FLAT = ("flat", "flat_padded")
RELATED = {"sphere": ("M1_Sphere",), "cube": ("M9_Affine", "M10a_Cubic", "M10b_Cubic", "M10c_Cubic", "M10d_Cubic"),
           "gaussian": ("M12_Norm",), "beta": ("Mbeta",)}


def without_anchor(f):
    """Inputs of a model that predicts log d directly from the statistics."""
    f = np.atleast_2d(f)
    return f.copy(), np.zeros(len(f))


def anchor_and_size(f):
    f = np.atleast_2d(f)
    c = anchor_log(f)
    return np.c_[c, f[:, LOG_N]], c


def one_statistic(column):
    """Inputs of a model that receives a single statistic and log N."""
    def f_(f):
        f = np.atleast_2d(f)
        return f[:, [column, LOG_N]], np.zeros(len(f))
    return f_


def inputs(variant, n_stats=None):
    return lambda f: model_inputs(np.atleast_2d(f)[:, :n_stats], variant)


FULL = inputs("full")


def reduced_priors(tr):
    """Parts of the prior, in groups that share one generator of random subsets."""
    m, latent = tr["map"], tr["latent"]
    return [(300, {"uniform ball and Gaussian mixture only": np.isin(latent, ("ball", "mixture")), "flat maps only": np.isin(m, FLAT)}),
            (400, {"GP fields and flat maps only": np.isin(m, FLAT + ("gp_field",)), "without trigonometric maps": m != "trigonometric",
                   "without polynomial maps": m != "polynomial", "without random sine waves": m != "sine_waves"}),
            (500, {"without noise": tr["noise"] == 0, "without GP fields": m != "gp_field", "without strong stretching": tr["stretch"] != "strong"}),
            (600, {"without the %s distribution" % k: latent != k for k in RELATED})]


def test_sets(args):
    """Statistics at three choices of center points: list of (manifold, d, F3) for each test set."""
    out = {"benchmark": [(r["manifold"], r["d"], r["F3"]) for r in load(path(args, "results", "benchmark.pkl")) if r["seed"] in BENCH_TEST_SEEDS]}
    for label, name in (("images, balanced", "balanced"), ("images, further bases", "further_bases")):
        fn = path(args, "results", "images_%s.pkl" % name)
        if os.path.exists(fn):
            out[label] = [(r["base"], r["d"], r["F3"]) for r in load(fn) if r["split"] == "test"]
    out["noise 0.05"] = [(r["manifold"], r["d"], r["F3"]) for r in load(path(args, "results", "replicates.pkl"))
                         if r["setting"] == "noise" and r["sigma"] == 0.05 and "F3" in r]
    out["unseen, d up to 12"] = [(r["family"], r["d"], r["F3"]) for r in load(path(args, "results", "unseen_families.pkl"))
                                 if r["family"] not in ("Lorenz attractor", "Henon map") and r["d"] <= 12]
    return out


def errors(g, inp, sets, te):
    """Relative errors (%) on every test set; the synthetic manifolds use one choice of center points."""
    out = {}
    for name, items in sets.items():
        e = []
        for _, d, f3 in items:
            x, c = inp(f3)
            e.append(100 * abs(np.exp((c + g.predict(x)).mean()) - d) / d)
        out[name] = np.array(e)
    for name, part in te.items():
        x, c = inp(part["F"])
        out[name] = 100 * np.abs(np.exp(c + g.predict(x)) - part["Y"]) / part["Y"]
    return out


if __name__ == "__main__":
    args = parser(__doc__).parse_args()
    folder = path(args, "training", "")
    tr, va = load_manifolds(folder, DIVISION["train"]), load_manifolds(folder, [DIVISION["stopping"]])
    te = {"held-out synthetic": load_manifolds(folder, [DIVISION["test"]]), "further synthetic": load_manifolds(folder, [DIVISION["comparison"]])}
    sets, n = test_sets(args), len(tr["Y"])
    everything, sizes = np.arange(n), [min(s, n) for s in SIZES]
    rows, related = [], []

    def train_and_test(name, seed, data, inp=FULL, objective="l1"):
        f, y, fv, yv = data
        g = fit_member(f, y, fv, yv, objective=objective, seed=seed, inputs=inp)
        e = errors(g, inp, sets, te)
        rows.append(dict(model=name, seed=seed, training_manifolds=len(y), **{k: v.mean() for k, v in e.items()}))
        print(seed, name, {k: round(float(v.mean()), 2) for k, v in e.items()}, flush=True)
        return e["benchmark"]

    def part(ix):
        return tr["F"][ix], tr["Y"][ix], va["F"], va["Y"]

    fixed = path(args, "training_fixed_scale", "")
    has_fixed = all(os.path.exists(os.path.join(fixed, "c%03d.npz" % c)) for c in range(17))
    if has_fixed:
        fx, fxv = load_manifolds(fixed, range(16)), load_manifolds(fixed, [16])
    else:
        print("models of the alternative prior are left out, because its manifolds have not been drawn (make_training_set.py --prior fixed_scale)")

    for seed in SEEDS[:1] if args.quick else SEEDS:
        train_and_test("full prior", seed, part(everything))
        train_and_test("squared-error loss", seed, part(everything), objective="l2")
        train_and_test("without anchor", seed, part(everything), without_anchor)
        train_and_test("anchor and log N only", seed, part(everything), anchor_and_size)
        train_and_test("multi-scale statistics only", seed, part(everything), inputs("multiscale_only"))
        train_and_test("without log-log and sub-sample statistics", seed, part(everything), inputs("without_loglog_and_subsample"))
        train_and_test("without sub-sample statistics and quantiles", seed, part(everything), inputs("without_subsample_and_quantiles"))
        for offset, group in reduced_priors(tr):
            rng = np.random.default_rng(offset + seed)
            if offset == 600 and has_fixed:                  # comparison of priors with the 37 statistics other than the log-log ratios
                inp = inputs("without_loglog", 37)
                train_and_test("alternative prior", seed, (fx["F"], fx["Y"], fxv["F"], fxv["Y"]), inp)
                train_and_test("same size, alternative prior", seed, part(np.sort(rng.choice(n, len(fx["Y"]), replace=False))), inp)
            for name, mask in group.items():
                a = train_and_test(name, seed, part(np.where(mask)[0]))
                b = train_and_test("same size, " + name, seed, part(np.sort(rng.choice(n, int(mask.sum()), replace=False))))
                if offset == 600:
                    related += [dict(removed=name, seed=seed, manifold=m, without=u, same_size=v) for (m, _, _), u, v in zip(sets["benchmark"], a, b)]
            if offset == 400:
                for size in sizes:
                    ix = np.sort(rng.choice(n, size, replace=False))
                    train_and_test("training size %d" % size, seed, part(ix))
                    train_and_test("training size %d, without anchor" % size, seed, part(ix), without_anchor)
                    if size == sizes[0]:                         # one fifth of the smallest training set for early stopping
                        k = size - size // 5
                        train_and_test("training size %d, including early stopping" % size, seed,
                                       (tr["F"][ix[:k]], tr["Y"][ix[:k]], tr["F"][ix[k:]], tr["Y"][ix[k:]]))

    five = pd.DataFrame(rows)
    save(rows, path(args, "results", "components.pkl"))
    table = five.drop(columns="seed").groupby("model", sort=False).agg(["mean", "std"])
    table.round(3).to_csv(path(args, "results", "components.csv"))
    print(table.round(2).to_string())

    per = pd.DataFrame(related)
    per.to_csv(path(args, "results", "components_without_distribution.csv"), index=False)
    for key, manifolds in RELATED.items():
        q = per[per.removed == "without the %s distribution" % key]
        print("without", key, "- all manifolds", q[["without", "same_size"]].mean().round(2).to_dict())
        print(q[q.manifold.isin(manifolds)].groupby("manifold")[["without", "same_size"]].mean().round(2).to_string())

    x, c = FULL(tr["F"])
    y, out = np.log(tr["Y"]) - c, []
    for seed in SEEDS[:1] if args.quick else SEEDS:
        others = {"random forest": RandomForestRegressor(300, min_samples_leaf=3, max_features=0.33, n_jobs=1, random_state=seed),
                  "neural network": make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(256, 256, 128), alpha=1e-4, learning_rate_init=1e-3,
                                                                                  max_iter=200, early_stopping=True, n_iter_no_change=15, random_state=seed))}
        if seed == 0:
            others["ridge regression"] = make_pipeline(StandardScaler(), RidgeCV(np.logspace(-2, 4, 13)))
        for name, m in others.items():
            out.append(dict(model=name, seed=seed, **{k: e.mean() for k, e in errors(m.fit(x, y), FULL, sets, te).items()}))
            print(seed, name, flush=True)
        for name, inp in (("boosted trees on the TwoNN statistic", one_statistic(TWONN)), ("boosted trees on the L2N2 statistic", one_statistic(LOGLOG[0]))):
            g = fit_member(tr["F"], tr["Y"], va["F"], va["Y"], seed=seed, inputs=inp)
            out.append(dict(model=name, seed=seed, **{k: e.mean() for k, e in errors(g, inp, sets, te).items()}))
    out = pd.DataFrame(out).drop(columns="seed").groupby("model", sort=False).agg(["mean", "std"])
    out.round(3).to_csv(path(args, "results", "other_regression_models.csv"))
    print(out.round(2).to_string())

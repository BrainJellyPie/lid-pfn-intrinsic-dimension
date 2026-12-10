"""Single tree models with one component removed or changed, compared with models trained on the full prior.

Part 1: inputs, loss, parts of the prior and training size (Supplementary Tables 15 and 17, Figs. 4 and 5(c)).
Part 2: anchor and reduced priors against models of the same training size (Supplementary Table 20, Fig. 5(b)).
Part 3: priors without one distribution of points, per benchmark manifold (Supplementary Table 21).
"""
import os
import numpy as np
import pandas as pd

from common import parser, path, save, load, load_chunks, SPLIT, BENCH_TEST_SEEDS
from lidpfn.model import fit_member, model_inputs
from lidpfn.statistics import anchor_log, LOG_N


def inputs_for(mode, variant="full"):
    if mode == "no_anchor":                       # predict log d directly from the statistics
        return lambda f: (np.atleast_2d(f).copy(), np.zeros(len(np.atleast_2d(f))))
    if mode == "anchor_and_logN":
        def g(f):
            f = np.atleast_2d(f)
            c = anchor_log(f)
            return np.c_[c, f[:, LOG_N]], c
        return g
    return lambda f: model_inputs(f, variant)


def evaluation_sets(args):
    sets = {}
    bench = load(path(args, "results", "benchmark.pkl"))
    sets["benchmark"] = [(r["d"], r["F3"]) for r in bench if r["seed"] in BENCH_TEST_SEEDS]
    sweep = load(path(args, "results", "sample_size_and_noise.pkl"))
    for s in (0.0, 0.005, 0.02, 0.05):
        sets["noise %.3g" % s] = [(r["d"], r["F3"]) for r in sweep if r["setting"] == "noise" and r["sigma"] == s]
    for name in ("balanced", "original_range"):
        fn = path(args, "results", "images_%s.pkl" % name)
        if os.path.exists(fn):
            sets["images " + name] = [(r["d"], r["F3"]) for r in load(fn) if r["split"] == "test"]
    return sets, [r for r in bench if r["seed"] in BENCH_TEST_SEEDS]


def estimate(model, inputs, f3, n_stats=None):
    f3 = f3[:, :n_stats] if n_stats else f3
    x, c = inputs(f3)
    return float(np.exp((c + model.predict(x)).mean()))


def evaluate(model, inputs, sets, test_chunk, n_stats=None):
    out = {name: 100 * np.mean([abs(estimate(model, inputs, f3, n_stats) - d) / d for d, f3 in items])
           for name, items in sets.items() if items}
    f = test_chunk["F"][:, :n_stats] if n_stats else test_chunk["F"]
    x, c = inputs(f)
    out["held-out synthetic"] = 100 * np.mean(np.abs(np.exp(c + model.predict(x)) - test_chunk["Y"]) / test_chunk["Y"])
    return out


if __name__ == "__main__":
    args = parser(__doc__).parse_args()
    folder = path(args, "training", "")
    tr = load_chunks(folder, SPLIT["train"])
    va = load_chunks(folder, [SPLIT["val"]])
    te = load_chunks(folder, [SPLIT["test"]])
    sets, bench = evaluation_sets(args)
    n_all = len(tr["Y"])
    everything = np.arange(n_all)
    results = {}

    def run(name, idx, mode="full", variant="full", objective="l1"):
        inputs = inputs_for(mode, variant)
        g = fit_member(tr["F"][idx], tr["Y"][idx], va["F"], va["Y"], objective=objective, inputs=inputs)
        results[name] = dict(training_manifolds=len(idx), **evaluate(g, inputs, sets, te))
        print(name, {k: round(v, 2) for k, v in results[name].items()}, flush=True)
        return g

    # ---- part 1
    run("single model, full prior", everything)
    run("multi-scale statistics only", everything, variant="multiscale_only")
    run("without log-log and sub-sample statistics", everything, variant="without_loglog_and_subsample")
    run("without sub-sample statistics, median and interquartile range at k=16", everything,
        variant="without_subsample_and_quantiles")
    run("squared-error loss", everything, objective="l2")
    reduced = {"prior without GP fields": tr["map"] != "gp_field", "prior without noise": tr["noise"] == 0,
               "prior without strong stretching": tr["stretch"] != "strong"}
    for name, mask in reduced.items():
        run(name, np.where(mask)[0])
    rng = np.random.default_rng(0)
    for size in (100, 200) if args.quick else (1000, 3000, 10000, 30000):
        run("training size %d" % size, np.sort(rng.choice(n_all, size, replace=False)))

    # comparison of priors: 16,000 manifolds each, the 37 statistics other than the log-log ratios
    fixed_folder = path(args, "training_fixed_scale", "")
    if all(os.path.exists(os.path.join(fixed_folder, "c%03d.npz" % c)) for c in range(17)):
        fx = load_chunks(fixed_folder, range(16))
        fxv = load_chunks(fixed_folder, [16])
        inputs = inputs_for("full", "without_loglog")
        sub = np.sort(rng.choice(n_all, len(fx["Y"]), replace=False))    # continues the generator of the training sizes
        for name, (f, y, fv, yv) in {"fixed GP length scale, more noise": (fx["F"], fx["Y"], fxv["F"], fxv["Y"]),
                                     "full prior, same number of manifolds": (tr["F"][sub], tr["Y"][sub], va["F"], va["Y"])}.items():
            g = fit_member(f[:, :37], y, fv[:, :37], yv, inputs=inputs)
            results[name] = dict(training_manifolds=len(y), **evaluate(g, inputs, sets, te, n_stats=37))
            print(name, {k: round(v, 2) for k, v in results[name].items()}, flush=True)
    else:
        print("skipping the comparison of priors: run make_training_set.py --prior fixed_scale first")

    # ---- part 2
    run("without anchor", everything, mode="no_anchor")
    run("anchor and log N only", everything, mode="anchor_and_logN")
    rng = np.random.default_rng(0)
    for name, mask in reduced.items():
        run("same-size full prior for " + name, np.sort(rng.choice(n_all, int(mask.sum()), replace=False)))

    t = pd.DataFrame(results).T
    save(results, path(args, "results", "components.pkl"))
    t.round(2).to_csv(path(args, "results", "components.csv"))
    print(t.round(2).to_string())

    # ---- part 3
    rng = np.random.default_rng(0)
    inputs = inputs_for("full")
    rows = []
    for latent in ("sphere", "cube", "gaussian", "beta"):
        idx = np.where(tr["latent"] != latent)[0]
        ref = np.sort(rng.choice(n_all, len(idx), replace=False))
        for tag, ii in (("without", idx), ("same-size full prior", ref)):
            g = fit_member(tr["F"][ii], tr["Y"][ii], va["F"], va["Y"])
            for r in bench:
                est = estimate(g, inputs, r["F3"])
                rows.append(dict(removed=latent, model=tag, sample=r["seed"], manifold=r["manifold"], d=r["d"],
                                 error=100 * abs(est - r["d"]) / r["d"]))
        print("without", latent, flush=True)
    per = pd.DataFrame(rows)
    per.to_csv(path(args, "results", "components_without_distribution.csv"), index=False)
    print(per.groupby(["removed", "model"]).error.mean().round(2).to_string())

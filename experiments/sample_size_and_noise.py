"""Benchmark manifolds at five sample sizes and four noise levels, with replicate samples and paired bootstrap intervals."""
import numpy as np
import pandas as pd
import skdim

from common import parser, path, save, load_model, benchmark_samples, lidpfn_columns
from lidpfn.baselines import classical_estimates, l2n2
from lidpfn.model import three_choice_statistics
from lidpfn.metrics import relative_error

SIZES = (300, 600, 1250, 2500, 5000)
NOISE = (0.0, 0.005, 0.02, 0.05)
SIZE_SEED, NOISE_SEED = 11, 13
REPLICATE_SEEDS = (101, 102, 103, 104)
REPLICATE_ESTIMATORS = ("LID-PFN", "TwoNN", "MLE", "GRIDE", "L2N2", "MiND-ML")


def replicate_estimates(x):
    return {"TwoNN": float(skdim.id.TwoNN().fit(x).dimension_), "MLE": float(skdim.id.MLE().fit(x, n_neighbors=20).dimension_),
            "GRIDE": float(skdim.id.GRIDE(n1=4).fit(x).dimension_), "L2N2": l2n2(x),
            "MiND-ML": float(skdim.id.MiND_ML(D=100).fit(x).dimension_)}


def paired(df, n_boot=4000):
    """Mean error per estimator over samples, and the paired difference to the most accurate other estimator."""
    out = []
    for label, sel in (("all", df), ("d<=6", df[df.d <= 6]), ("d>6", df[df.d > 6])):
        per = sel.groupby("manifold")[[e + "_err" for e in REPLICATE_ESTIMATORS]].mean()
        means = 100 * per.mean()
        best = min(REPLICATE_ESTIMATORS[1:], key=lambda e: means[e + "_err"])
        diff = 100 * (per["LID-PFN_err"] - per[best + "_err"]).values
        rng = np.random.default_rng(0)
        boot = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(n_boot)]
        out.append(dict(range=label, samples=sel["sample"].nunique(), best_other=best, difference=diff.mean(),
                        low=np.quantile(boot, 0.025), high=np.quantile(boot, 0.975),
                        **{e: means[e + "_err"] for e in REPLICATE_ESTIMATORS}))
    return out


if __name__ == "__main__":
    args = parser(__doc__).parse_args()
    model = load_model(args)
    sizes, noise, rep_seeds, limit = ((300, 2500), (0.0, 0.05), REPLICATE_SEEDS[:1], 4) if args.quick else (SIZES, NOISE, REPLICATE_SEEDS, None)
    single, reps = [], []
    plan = [("N", n, 0.0, SIZE_SEED) for n in sizes] + [("noise", 2500, s, NOISE_SEED) for s in noise]
    for kind, n, sigma, seed in plan:
        for name, d, x in benchmark_samples(seed, n, sigma, limit=limit):
            est, _ = classical_estimates(x, skip=("DANCo",) if (n > 2500 or args.quick) else ())
            f3 = three_choice_statistics(x)
            single.append(dict(setting=kind, N=n, sigma=sigma, seed=seed, manifold=name, d=d, F3=f3, **est,
                               **lidpfn_columns(model, f3)))
            reps.append(dict(setting=kind, N=n, sigma=sigma, sample=seed, manifold=name, d=d,
                             **{e: single[-1][e] for e in REPLICATE_ESTIMATORS}))
        for rseed in rep_seeds:
            for name, d, x in benchmark_samples(rseed, n, sigma, unique=False, limit=limit):
                r = replicate_estimates(x)
                r["LID-PFN"] = model.from_statistics(three_choice_statistics(x))["estimate"]
                reps.append(dict(setting=kind, N=n, sigma=sigma, sample=rseed, manifold=name, d=d, **r))
        print(kind, n, sigma, flush=True)
    save(single, path(args, "results", "sample_size_and_noise.pkl"))
    s = pd.DataFrame(single)
    cols = [c for c in s.columns if c not in ("setting", "N", "sigma", "seed", "manifold", "d", "F3", "lower", "upper", "log_sigma")]
    err = s[cols].apply(lambda c: relative_error(c, s.d)) * 100
    table = pd.concat([s[["setting", "N", "sigma"]], err], axis=1).groupby(["setting", "N", "sigma"]).mean()
    table.round(2).to_csv(path(args, "results", "sample_size_and_noise.csv"))
    print(table.round(2).to_string())
    r = pd.DataFrame(reps)
    for e in REPLICATE_ESTIMATORS:
        r[e + "_err"] = relative_error(r[e], r.d)
    rows = []
    for (kind, n, sigma), g in r.groupby(["setting", "N", "sigma"]):
        for row in paired(g):
            rows.append(dict(setting=kind, N=n, sigma=sigma, **row))
    rt = pd.DataFrame(rows)
    rt.round(3).to_csv(path(args, "results", "replicates.csv"), index=False)
    print(rt.round(2).to_string(index=False))

"""Benchmark manifolds at five sample sizes and four noise levels, with replicate samples and paired bootstrap intervals."""
import numpy as np
import pandas as pd
import skdim

from common import parser, path, save, load_model, benchmark_samples, lidpfn_columns
from lidpfn.classical_estimators import classical_estimates, danco_reused, geomle, l2n2
from lidpfn.model import three_choice_statistics
from lidpfn.metrics import relative_error

SIZES = (300, 600, 1250, 2500, 5000)
NOISE = (0.0, 0.005, 0.02, 0.05)
SIZE_SEED, NOISE_SEED = 11, 13
REPLICATE_SEEDS = (101, 102, 103, 104)
GAUSSIAN = (0.0145, 0.05)       # standard deviations; the first equals that of uniform noise of width 0.05
REPLICATE_ESTIMATORS = ("LID-PFN", "TwoNN", "MLE", "GRIDE", "L2N2", "MiND-ML")
TABLE_SETTINGS = (("N", 300, 0.0), ("noise", 2500, 0.05))      # settings of Table 1, for which TLE and MADA are computed as well


def replicate_estimates(x):
    return {"TwoNN": float(skdim.id.TwoNN().fit(x).dimension_), "MLE": float(skdim.id.MLE().fit(x, n_neighbors=20).dimension_),
            "GRIDE": float(skdim.id.GRIDE(n1=4).fit(x).dimension_), "L2N2": l2n2(x),
            "MiND-ML": float(skdim.id.MiND_ML(D=100).fit(x).dimension_)}


def paired(df, n_boot=4000):
    """Mean error per estimator over samples, and the paired difference to the most accurate other estimator."""
    out = []
    names = [e for e in REPLICATE_ESTIMATORS + ("GeoMLE", "DANCo") if df[e + "_err"].notna().any()]
    for label, sel in (("all", df), ("d<=6", df[df.d <= 6]), ("d>6", df[df.d > 6])):
        per = sel.groupby("manifold")[[e + "_err" for e in names]].mean()
        means = 100 * per.mean()
        best = min(names[1:], key=lambda e: means[e + "_err"])
        diff = 100 * (per["LID-PFN_err"] - per[best + "_err"]).values
        rng = np.random.default_rng(0)
        boot = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(n_boot)]
        out.append(dict(range=label, samples=sel["sample"].nunique(), best_other=best, difference=diff.mean(),
                        low=np.quantile(boot, 0.025), high=np.quantile(boot, 0.975),
                        **{e: means[e + "_err"] for e in names}))
    return out


if __name__ == "__main__":
    args = parser(__doc__).parse_args()
    model = load_model(args)
    sizes, noise, rep_seeds, limit = ((300, 2500), (0.0, 0.05), REPLICATE_SEEDS[:1], 4) if args.quick else (SIZES, NOISE, REPLICATE_SEEDS, None)
    single, replicates = [], []
    conditions = [("N", n, 0.0, SIZE_SEED) for n in sizes] + [("noise", 2500, s, NOISE_SEED) for s in noise]
    for kind, n, sigma, seed in conditions:
        for name, d, x in benchmark_samples(seed, n, sigma, limit=limit):
            est, _ = classical_estimates(x, skip=("DANCo",) if (n > 2500 or args.quick) else ())
            f3 = three_choice_statistics(x)
            single.append(dict(setting=kind, N=n, sigma=sigma, seed=seed, manifold=name, d=d, F3=f3, **est,
                               **lidpfn_columns(model, f3)))
            replicates.append(dict(setting=kind, N=n, sigma=sigma, sample=seed, manifold=name, d=d, GeoMLE=geomle(x),
                             **{e: single[-1][e] for e in REPLICATE_ESTIMATORS + ("Anchor", "DANCo", "TLE", "MADA") if e in single[-1]}))
        for rseed in rep_seeds:
            for name, d, x in benchmark_samples(rseed, n, sigma, unique=False, limit=limit):
                r, f3 = replicate_estimates(x), three_choice_statistics(x)
                fit = model.from_statistics(f3)
                r.update({"LID-PFN": fit["estimate"], "Anchor": fit["anchor"], "F3": f3, "GeoMLE": geomle(np.unique(x, axis=0))})
                if n <= 2500:
                    r["DANCo"] = danco_reused(x, x.shape[1])
                if (kind, n, sigma) in TABLE_SETTINGS:
                    r.update(TLE=float(skdim.id.TLE().fit(x).dimension_), MADA=float(skdim.id.MADA().fit(x).dimension_))
                replicates.append(dict(setting=kind, N=n, sigma=sigma, sample=rseed, manifold=name, d=d, **r))
        print(kind, n, sigma, flush=True)
    for sigma in GAUSSIAN[:1] if args.quick else GAUSSIAN:
        for seed in (NOISE_SEED,) + tuple(rep_seeds):
            for name, d, x in benchmark_samples(seed, 2500, sigma, unique=False, limit=limit, noise_type="normal"):
                r, f3 = replicate_estimates(x), three_choice_statistics(x)
                r.update({"LID-PFN": model.from_statistics(f3)["estimate"], "F3": f3, "GeoMLE": geomle(np.unique(x, axis=0))})
                replicates.append(dict(setting="Gaussian noise", N=2500, sigma=sigma, sample=seed, manifold=name, d=d, **r))
        print("Gaussian noise", sigma, flush=True)
    save(single, path(args, "results", "sample_size_and_noise.pkl"))
    save(replicates, path(args, "results", "replicates.pkl"))
    s = pd.DataFrame(single)
    cols = [c for c in s.columns if c not in ("setting", "N", "sigma", "seed", "manifold", "d", "F3", "lower", "upper", "log_error_size")]
    err = s[cols].apply(lambda c: relative_error(c, s.d)) * 100
    table = pd.concat([s[["setting", "N", "sigma"]], err], axis=1).groupby(["setting", "N", "sigma"]).mean()
    table.round(2).to_csv(path(args, "results", "sample_size_and_noise.csv"))
    print(table.round(2).to_string())
    r = pd.DataFrame(replicates)
    if "DANCo" not in r:
        r["DANCo"] = np.nan
    for e in REPLICATE_ESTIMATORS + ("GeoMLE", "DANCo"):
        r[e + "_err"] = relative_error(r[e], r.d)
    five = [e for e in REPLICATE_ESTIMATORS + ("GeoMLE", "Anchor", "DANCo", "TLE", "MADA") if e in r]
    means = r[five].apply(lambda c: 100 * relative_error(c, r.d)).groupby([r.setting, r.N, r.sigma]).mean()
    means.round(3).to_csv(path(args, "results", "five_samples.csv"))
    print(means.round(2).to_string())
    rows = []
    for (kind, n, sigma), g in r.groupby(["setting", "N", "sigma"]):
        for row in paired(g):
            rows.append(dict(setting=kind, N=n, sigma=sigma, **row))
    rt = pd.DataFrame(rows)
    rt.round(3).to_csv(path(args, "results", "replicates.csv"), index=False)
    print(rt.round(2).to_string(index=False))

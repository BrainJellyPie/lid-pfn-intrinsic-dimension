"""Benchmark manifolds with properties of recorded data (outliers, unequal noise, rounded values), and new manifolds
of three maps of the prior at combinations of dimension and sample size."""
import numpy as np
import pandas as pd

from common import parser, path, save, load_model, benchmark_samples, lidpfn_columns
from sample_size_and_noise import replicate_estimates
from system_variants import evaluate, report
from lidpfn.classical_estimators import geomle, l2n2
from lidpfn.metrics import relative_error
from lidpfn.model import three_choice_statistics
from lidpfn.prior import sample_manifold

SAMPLES = (101, 102, 103, 104, 105)
NOISE_SD = 0.0145               # root-mean-square standard deviation of the unequal noise
RATIO = 100                     # range of the standard deviations between the variables
OUTLIERS, SPREAD = 0.02, 3      # share of outliers and half the edge length of their cube, in root-mean-square standard deviations
LEVELS = 255


def unequal_noise(x, rng):
    w = np.exp(rng.uniform(0, np.log(RATIO), x.shape[1]))
    w *= NOISE_SD / np.sqrt((w ** 2).mean())
    return x + w * rng.standard_normal(x.shape)


def rounded(x):
    h = (x.max(0) - x.min(0)).max() / LEVELS
    return np.round(x / h) * h


def with_outliers(x, rng):
    y, k = x.copy(), int(OUTLIERS * len(x))
    j = rng.choice(len(x), k, replace=False)
    y[j] = x.mean(0) + rng.uniform(-1, 1, (k, x.shape[1])) * SPREAD * np.sqrt(x.var(0).mean())
    return y


def with_geomle(model, x):
    return dict(GeoMLE=geomle(np.unique(x, axis=0)), **evaluate(model, x))


if __name__ == "__main__":
    args = parser(__doc__).parse_args()
    model, rows = load_model(args), []
    for s in SAMPLES[:1] if args.quick else SAMPLES:
        for name, d, x in benchmark_samples(s, 400 if args.quick else 2500, unique=False, limit=4 if args.quick else None):
            rng = np.random.default_rng([s, int(d), len(name)])
            info = dict(manifold=name, d=d, sample=s)
            rows.append(dict(data="unequal noise", **info, **with_geomle(model, unequal_noise(x, rng))))
            y = rounded(x)
            rows.append(dict(data="rounded, repeated points removed", **info, **with_geomle(model, y)))
            rows.append(dict(data="rounded, repeated points kept", **info, **replicate_estimates(y), **lidpfn_columns(model, three_choice_statistics(y))))
            rows.append(dict(data="outliers", **info, **with_geomle(model, with_outliers(x, rng))))
        print(s, flush=True)
    save(rows, path(args, "results", "recorded_data.pkl"))
    t = report(rows, ["data"], path(args, "results", "recorded_data.csv"))
    print("GeoMLE", pd.Series(100 * relative_error(t.GeoMLE, t.d)).groupby(t.data).mean().round(2).to_dict())

    rows = []
    for s in range(1 if args.quick else 5):
        for j, m in enumerate(("flat", "sine_waves", "gp_field")):
            for d in (2, 10) if args.quick else (2, 5, 10, 20, 40, 60):
                for n in (300,) if args.quick else (300, 600, 1250, 2500, 5000):
                    x = sample_manifold(np.random.default_rng([1001, s, j, d, n]), d=d, n=n, map_kind=m)[0]
                    r = lidpfn_columns(model, three_choice_statistics(x))
                    two = replicate_estimates(x)["TwoNN"]
                    rows.append(dict(map=m, d=d, N=n, sample=s, error=100 * relative_error(r["LID-PFN"], d), width=r["upper"] / r["lower"],
                                     TwoNN_error=100 * relative_error(two, d), L2N2=l2n2(x)))
        print("dimension and sample size", s, flush=True)
    t = pd.DataFrame(rows)
    table = t.groupby(["d", "N"]).agg(error=("error", "mean"), width=("width", "median"), TwoNN_error=("TwoNN_error", "mean")).unstack()
    table.round(3).to_csv(path(args, "results", "dimension_and_size.csv"))
    print(table.round(2).to_string())

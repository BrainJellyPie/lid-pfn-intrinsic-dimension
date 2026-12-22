"""Benchmark manifolds: LID-PFN against 13 classical estimators, and against classical estimators tuned on a separate sample."""
import time
import numpy as np
import pandas as pd

from common import (parser, path, save, load, load_model, benchmark_samples, lidpfn_columns,
                    BENCH_VALIDATION_SEED, BENCH_TEST_SEEDS)
from lidpfn.classical_estimators import classical_estimates, tuning_options, l2n2_calibration
from lidpfn.model import three_choice_statistics
from lidpfn.metrics import summary, relative_error, paired_interval


def compare_estimators(model, seeds, n=2500, limit=None, skip=()):
    rows = []
    for seed in seeds:
        for name, d, x in benchmark_samples(seed, n, limit=limit):
            est, sec = classical_estimates(x, skip=skip)
            t = time.time()
            f3 = three_choice_statistics(x)
            r = lidpfn_columns(model, f3)
            sec["LID-PFN"] = time.time() - t
            rows.append(dict(seed=seed, manifold=name, d=d, N=len(x), D=x.shape[1], F3=f3, seconds=sec, **est, **r))
            print(seed, name, d, "LID-PFN %.2f" % r["LID-PFN"], flush=True)
    return rows


def tuned_comparison(model, seeds, n=2500, limit=None, slow=True):
    """Choose each classical estimator's option, with or without rounding, on the validation sample."""
    rows = []
    for seed in seeds:
        for name, d, x in benchmark_samples(seed, n, limit=limit):
            opts = tuning_options(x, slow=slow)
            stat = opts.pop("L2N2 statistic")
            for top in (20, 40, 80):
                dims, label = tuple(range(1, top + 1)), "L2N2 Gaussian d<=%d" % top
                a, b = l2n2_calibration(len(x), dims)
                opts[label] = float(np.exp(a * stat + b))
            opts["L2N2 statistic"] = stat
            opts["LID-PFN"] = model.from_statistics(three_choice_statistics(x))["estimate"]
            rows.append(dict(seed=seed, manifold=name, d=d, **opts))
    t = pd.DataFrame(rows)
    val = t[t.seed == seeds[0]]
    # L2N2 calibrated on the validation sample: least squares of log d on the statistic
    a, b = np.linalg.lstsq(np.c_[val["L2N2 statistic"], np.ones(len(val))], np.log(val.d), rcond=None)[0]
    t["L2N2 tuning sample"] = np.exp(a * t["L2N2 statistic"] + b)
    t = t.drop(columns="L2N2 statistic")
    groups = {g: [c for c in t.columns if c.startswith(g)] for g in
              ("TwoNN", "MLE", "TLE", "GRIDE", "DANCo", "MiND-ML", "L2N2", "FCI", "GeoMLE", "LID-PFN")}
    test = t[t.seed != seeds[0]]
    own = relative_error(test["LID-PFN"].clip(lower=1).round(), test.d)
    out = []
    for g, cols in groups.items():
        if not cols:
            continue
        best = None
        for c in cols:
            for rounded in (False, True):
                v = t[c].clip(lower=1).round() if rounded else t[c]
                e_val = relative_error(v[t.seed == seeds[0]], t.d[t.seed == seeds[0]]).mean()
                if best is None or e_val < best[0]:
                    best = (e_val, c, rounded)
        e_val, c, rounded = best
        v = test[c].clip(lower=1).round() if rounded else test[c]
        err = relative_error(v, test.d)
        low, high = paired_interval(own - err, test.manifold.values)
        out.append(dict(estimator=g, option=c, rounded=rounded, validation_err_pct=100 * e_val, test_err_pct=100 * err.mean(),
                        difference=100 * (own - err).mean(), low=100 * low, high=100 * high))
    return pd.DataFrame(out).sort_values("test_err_pct")


if __name__ == "__main__":
    p = parser(__doc__)
    p.add_argument("--tuned", action="store_true", help="also compare with tuned classical estimators")
    args = p.parse_args()
    model = load_model(args)
    out = path(args, "results", "benchmark.pkl")
    seeds = (BENCH_VALIDATION_SEED,) + (BENCH_TEST_SEEDS[:1] if args.quick else BENCH_TEST_SEEDS)
    limit, skip = (4, ("DANCo",)) if args.quick else (None, ())
    rows = compare_estimators(model, seeds, limit=limit, skip=skip)
    save(rows, out)
    t = pd.DataFrame(rows)
    test = t[t.seed.isin(BENCH_TEST_SEEDS)]
    names = [c for c in test.columns if c not in ("seed", "manifold", "d", "N", "D", "F3", "seconds", "lower", "upper", "log_error_size")]
    s = summary(test[names].reset_index(drop=True), test.d.values, clusters=test.manifold.values)
    s.round(3).to_csv(path(args, "results", "benchmark_summary.csv"))
    print(s.round(2).to_string())
    flat = test.manifold.str.match("M1_|M2_|M9_|M10|M12")          # flat, spherical or Gaussian manifolds
    e = test[names].apply(lambda c: 100 * relative_error(c, test.d))
    groups = pd.DataFrame({"flat, spherical or Gaussian": e[flat].mean(), "curved or unevenly sampled": e[~flat].mean()})
    groups.round(3).to_csv(path(args, "results", "benchmark_geometry.csv"))
    print(groups.round(2).to_string())
    seconds = pd.DataFrame(list(test.seconds)).median().sort_values()
    seconds.round(4).to_csv(path(args, "results", "benchmark_seconds.csv"))
    print("median computation time per data set (s)\n" + seconds.round(3).to_string())
    if args.tuned:
        tuned = tuned_comparison(model, seeds, limit=limit, slow=not args.quick)
        tuned.round(3).to_csv(path(args, "results", "benchmark_tuned.csv"), index=False)
        print(tuned.round(2).to_string(index=False))

"""Coverage and width of the conformal intervals, detection of large errors and recalibration on images."""
import os
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from common import parser, path, load, load_model, SPLIT, BENCH_TEST_SEEDS

LEVELS = (0.68, 0.8, 0.9, 0.95)


def rows_of(model, items):
    out = []
    for d, f3, extra in items:
        r = {lv: model.from_statistics(f3, lv) for lv in LEVELS}
        row = dict(d=d, estimate=r[0.9]["estimate"], log_sigma=r[0.9]["log_sigma"], **extra)
        for lv in LEVELS:
            row["cov%d" % round(100 * lv)] = r[lv]["lower"] <= d <= r[lv]["upper"]
            row["width%d" % round(100 * lv)] = r[lv]["upper"] / r[lv]["lower"]
        out.append(row)
    t = pd.DataFrame(out)
    t["rel_err"] = (t.estimate - t.d).abs() / t.d
    return t


if __name__ == "__main__":
    args = parser(__doc__).parse_args()
    model = load_model(args)
    te = np.load(path(args, "training", "c%03d_three_choices.npz" % SPLIT["test"]))
    tz = np.load(path(args, "training", "c%03d.npz" % SPLIT["test"]), allow_pickle=True)
    sets = {"held-out synthetic": rows_of(model, [(d, f, dict(N=n, eta=e, map=m)) for d, f, n, e, m in
                                                  zip(te["Y"], te["F3"], tz["N"], tz["noise"], tz["map"])])}
    bench = load(path(args, "results", "benchmark.pkl"))
    sets["benchmark"] = rows_of(model, [(r["d"], r["F3"], {}) for r in bench if r["seed"] in BENCH_TEST_SEEDS])
    for name in ("balanced", "original_range"):
        fn = path(args, "results", "images_%s.pkl" % name)
        if os.path.exists(fn):
            sets["images " + name] = rows_of(model, [(r["d"], r["F3"], dict(base=("obj" if r["source"] == "coil" else "") + r["base"]))
                                                     for r in load(fn) if r["split"] == "test"])
    cov = pd.DataFrame({k: {**{"n": len(v)}, **{"coverage %d%%" % round(100 * lv): 100 * v["cov%d" % round(100 * lv)].mean() for lv in LEVELS},
                            **{"median width %d%%" % round(100 * lv): v["width%d" % round(100 * lv)].median() for lv in LEVELS}}
                        for k, v in sets.items()}).T
    cov.round(3).to_csv(path(args, "results", "interval_coverage.csv"))
    print(cov.round(2).to_string())

    h = sets["held-out synthetic"]
    h["dimension"] = pd.cut(h.d, [0, 12, 40, 80], labels=["1-12", "13-40", "41-80"])
    h["sample size"] = pd.qcut(h.N, 3)
    h["noise fraction"] = pd.cut(h.eta, [-1, 0, 0.1, 1], labels=["0", "<=0.1", ">0.1"])
    for col in ("dimension", "sample size", "noise fraction", "map"):
        print(h.groupby(col, observed=True).agg(n=("cov90", "size"), coverage90=("cov90", "mean"), width=("width90", "median"),
                                                 error=("rel_err", "mean")).round(3).to_string(), "\n")

    other = pd.concat([v for k, v in sets.items() if k != "held-out synthetic"])
    y = (other.rel_err > 0.2).astype(int)
    if y.nunique() == 2:
        print("benchmark and image sets: area under the ROC curve of the interval width for errors above 20%%: %.3f"
              % roc_auc_score(y, other.log_sigma))
    else:
        print("benchmark and image sets: errors above 20% are absent or universal, so no ROC curve")

    for name in ("images balanced", "images original_range"):
        if name not in sets:
            continue
        s = sets[name].copy()
        s["score"] = np.abs(np.log(s.d) - np.log(s.estimate)) / np.exp(s.log_sigma)
        bases = np.array(sorted(s.base.unique()))
        covs = []
        for rep in range(10):
            cal = np.random.default_rng(rep).choice(bases, len(bases) // 2, replace=False)   # 7 of the 14 test base images
            c, t = s[s.base.isin(cal)], s[~s.base.isin(cal)]
            q = np.quantile(c.score, min(1.0, np.ceil((len(c) + 1) * 0.9) / len(c)))
            covs.append(np.mean(t.score <= q))
        print("%s: 90%% coverage %.1f%%, recalibrated on half of the base images %.1f%% (range %.1f-%.1f%%)"
              % (name, 100 * s.cov90.mean(), 100 * np.mean(covs), 100 * min(covs), 100 * max(covs)))

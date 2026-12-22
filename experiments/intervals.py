"""Coverage and width of the conformal intervals, other interval constructions, error by interval width, detection of large
errors and recalibration on images."""
import os
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from common import parser, path, load, load_model, load_manifolds, DIVISION, BENCH_TEST_SEEDS
from lidpfn.model import model_inputs

LEVELS = (0.68, 0.8, 0.9, 0.95)


def rows_of(model, items):
    out = []
    for d, f3, extra in items:
        r = {lv: model.from_statistics(f3, lv) for lv in LEVELS}
        row = dict(d=d, estimate=r[0.9]["estimate"], log_error_size=r[0.9]["log_error_size"], **extra)
        for lv in LEVELS:
            row["cov%d" % round(100 * lv)] = r[lv]["lower"] <= d <= r[lv]["upper"]
            row["width%d" % round(100 * lv)] = r[lv]["upper"] / r[lv]["lower"]
        out.append(row)
    t = pd.DataFrame(out)
    t["rel_err"] = (t.estimate - t.d).abs() / t.d
    return t


def quantile_models(tr, va, levels=(0.05, 0.95)):
    """Boosted trees for the lower and the upper quantile of the correction."""
    import lightgbm as lgb
    x, c = model_inputs(tr["F"])
    xv, cv = model_inputs(va["F"])
    out = {}
    for q in levels:
        out[q] = lgb.LGBMRegressor(objective="quantile", alpha=q, n_estimators=5000, learning_rate=0.03, num_leaves=31, min_child_samples=20,
                                   subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, n_jobs=1, verbose=-1, random_state=0)
        out[q].fit(x, np.log(tr["Y"]) - c, eval_set=[(xv, np.log(va["Y"]) - cv)], callbacks=[lgb.early_stopping(200, verbose=False)])
    return out


def interval_inputs(model, quantiles, items):
    """Log estimate, spread of the five models, error size and quantiles for data sets given as (d, statistics)."""
    rows = []
    for d, f3 in items:
        x, c = model_inputs(f3)
        members = np.array([(c + g.predict(x)).mean() for g in model.members])
        rows.append(dict(y=np.log(d), m=members.mean(), spread=members.std(ddof=1), size=model.error_size(f3).mean(),
                         low=(c + quantiles[0.05].predict(x)).mean(), high=(c + quantiles[0.95].predict(x)).mean()))
    return pd.DataFrame(rows)


CONSTRUCTIONS = {          # conformity score, and the interval for a given quantile of the scores
    "error-size model": (lambda t: (t.y - t.m).abs() / t["size"], lambda t, q: (t.m - q * t["size"], t.m + q * t["size"])),
    "constant width": (lambda t: (t.y - t.m).abs(), lambda t, q: (t.m - q, t.m + q)),
    "spread of the five models": (lambda t: (t.y - t.m).abs() / (t.spread + 0.001), lambda t, q: (t.m - q * (t.spread + 0.001), t.m + q * (t.spread + 0.001))),
    "quantile regression": (lambda t: np.maximum(t.low - t.y, t.y - t.high), lambda t, q: (t.low - q, t.high + q))}


def compare_constructions(calibration, sets, level=0.9):
    a, n = 1 - level, len(calibration)
    rows = []
    for name, (score, interval) in CONSTRUCTIONS.items():
        q = np.quantile(score(calibration), min(1.0, np.ceil((n + 1) * level) / n))
        for label, t in sets.items():
            lo, hi = interval(t, q)
            missed = np.maximum(lo - t.y, 0) + np.maximum(t.y - hi, 0)
            rows.append(dict(construction=name, data=label, coverage=100 * float((missed == 0).mean()), median_width=float(np.exp(hi - lo).median()),
                             interval_score=float((hi - lo + 2 / a * missed).mean())))
    return pd.DataFrame(rows)


def coverage_over_divisions(calibration, held_out, level=0.9, repeats=500):
    """Coverage for random divisions of the calibration and held-out manifolds into two halves."""
    t = pd.concat([calibration, held_out], ignore_index=True)
    s = CONSTRUCTIONS["error-size model"][0](t).values
    n, out, rng = len(calibration), [], np.random.default_rng(0)
    for _ in range(repeats):
        o = rng.permutation(len(s))
        q = np.quantile(s[o[:n]], min(1.0, np.ceil((n + 1) * level) / n))
        out.append(100 * np.mean(s[o[n:]] <= q))
    return np.mean(out), np.quantile(out, 0.025), np.quantile(out, 0.975)


def detection(t, ranges=((0, 3), (3, 6), (6, 12), (12, np.inf))):
    """Share of the pairs of an estimate with an error above 20% and a more accurate one that a score orders correctly.

    Scores: the predicted error size, the estimate itself, and the predicted error size for pairs of estimates in the same range.
    """
    bad = t.rel_err > 0.2
    if bad.nunique() < 2:
        return dict(width=np.nan, estimate=np.nan, width_similar_estimate=np.nan)
    good_pairs = pairs = 0.0
    for low, high in ranges:
        part = (t.estimate > low) & (t.estimate <= high)
        a, b = t.log_error_size[part & bad].values, t.log_error_size[part & ~bad].values
        good_pairs += (a[:, None] > b[None]).sum() + 0.5 * (a[:, None] == b[None]).sum()
        pairs += len(a) * len(b)
    return dict(width=roc_auc_score(bad, t.log_error_size), estimate=roc_auc_score(bad, t.estimate),
                width_similar_estimate=good_pairs / pairs if pairs else np.nan)


if __name__ == "__main__":
    args = parser(__doc__).parse_args()
    model = load_model(args)
    te = np.load(path(args, "training", "c%03d_three_choices.npz" % DIVISION["test"]))
    tz = np.load(path(args, "training", "c%03d.npz" % DIVISION["test"]), allow_pickle=True)
    sets = {"held-out synthetic": rows_of(model, [(d, f, dict(N=n, eta=e, map=m)) for d, f, n, e, m in
                                                  zip(te["Y"], te["F3"], tz["N"], tz["noise"], tz["map"])])}
    bench = load(path(args, "results", "benchmark.pkl"))
    sets["benchmark"] = rows_of(model, [(r["d"], r["F3"], dict(TwoNN=r["TwoNN"])) for r in bench if r["seed"] in BENCH_TEST_SEEDS])
    for name in ("balanced", "further_bases", "original_range"):
        fn = path(args, "results", "images_%s.pkl" % name)
        if os.path.exists(fn):
            sets["images " + name] = rows_of(model, [(r["d"], r["F3"], dict(base=("obj" if r["source"] == "coil" else "") + r["base"], TwoNN=r["TwoNN"]))
                                                     for r in load(fn) if r["split"] == "test"])
    for label, fn, keep in (("unseen families", "unseen_families.pkl", lambda r: r["family"] not in ("Lorenz attractor", "Henon map")),
                            ("simulated systems", "simulated_systems.pkl", lambda r: r["noise"] == 0)):
        if os.path.exists(path(args, "results", fn)):
            sets[label] = rows_of(model, [(r["d"], r["F3"], dict(TwoNN=r["TwoNN"])) for r in load(path(args, "results", fn)) if keep(r)])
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

    groups = {k: (k,) for k in sets if not k.startswith("images")}
    groups["images, balanced sets"] = tuple(k for k in ("images balanced", "images further_bases") if k in sets)
    groups["images, original range"] = tuple(k for k in ("images original_range",) if k in sets)
    auc = pd.DataFrame({label: detection(pd.concat([sets[k] for k in members])) for label, members in groups.items() if members}).T
    auc.round(3).to_csv(path(args, "results", "large_error_detection.csv"))
    print("area under the ROC curve for errors above 20%")
    print(auc.round(2).to_string())

    halves = []                                     # errors on the data sets with the narrower and the wider intervals
    for label, v in sets.items():
        if "TwoNN" not in v:
            continue
        v = v.assign(two=100 * (v.TwoNN - v.d).abs() / v.d, own=100 * v.rel_err).sort_values("width90", kind="stable")
        k = len(v) // 2
        halves.append({"data": label, "n": len(v), "largest width, narrower half": v.width90.iloc[:k].max(),
                       **{"%s, %s half" % (e, h): q[c].mean() for h, q in (("narrower", v[:k]), ("wider", v[k:])) for e, c in (("LID-PFN", "own"), ("TwoNN", "two"))}})
    pd.DataFrame(halves).round(3).to_csv(path(args, "results", "error_by_width.csv"), index=False)
    print(pd.DataFrame(halves).round(2).to_string(index=False))

    for name in ("images balanced", "images original_range"):
        if name not in sets:
            continue
        s = sets[name].copy()
        s["score"] = np.abs(np.log(s.d) - np.log(s.estimate)) / np.exp(s.log_error_size)
        bases = np.array(sorted(s.base.unique()))
        covs = []
        for rep in range(10):
            cal = np.random.default_rng(rep).choice(bases, len(bases) // 2, replace=False)   # 7 of the 14 test base images
            c, t = s[s.base.isin(cal)], s[~s.base.isin(cal)]
            q = np.quantile(c.score, min(1.0, np.ceil((len(c) + 1) * 0.9) / len(c)))
            covs.append(np.mean(t.score <= q))
        print("%s: 90%% coverage %.1f%%, recalibrated on half of the base images %.1f%% (range %.1f-%.1f%%)"
              % (name, 100 * s.cov90.mean(), 100 * np.mean(covs), 100 * min(covs), 100 * max(covs)))

    # other constructions of the intervals from the same training and calibration manifolds
    folder = path(args, "training", "")
    calib = np.load(os.path.join(folder, "c%03d_three_choices.npz" % DIVISION["calibration"]))
    quantiles = quantile_models(load_manifolds(folder, DIVISION["train"]), load_manifolds(folder, [DIVISION["stopping"]]))
    calibration = interval_inputs(model, quantiles, zip(calib["Y"], calib["F3"]))
    items = {"held-out synthetic": list(zip(te["Y"], te["F3"])), "benchmark": [(r["d"], r["F3"]) for r in bench if r["seed"] in BENCH_TEST_SEEDS]}
    for label, fn, keep in (("images balanced", "images_balanced.pkl", lambda r: r["split"] == "test"),
                            ("images further_bases", "images_further_bases.pkl", lambda r: r["split"] == "test"),
                            ("unseen families", "unseen_families.pkl", lambda r: r["family"] not in ("Lorenz attractor", "Henon map")),
                            ("simulated systems", "simulated_systems.pkl", lambda r: r["noise"] == 0)):
        if os.path.exists(path(args, "results", fn)):
            items[label] = [(r["d"], r["F3"]) for r in load(path(args, "results", fn)) if keep(r)]
    inputs = {k: interval_inputs(model, quantiles, v) for k, v in items.items()}
    comparison = compare_constructions(calibration, inputs)
    comparison.round(4).to_csv(path(args, "results", "interval_constructions.csv"), index=False)
    print(comparison.pivot(index="data", columns="construction", values=["coverage", "median_width", "interval_score"]).round(2).to_string())
    print("coverage of the 90%% intervals over 500 divisions: mean %.1f%%, 95%% of the divisions between %.1f%% and %.1f%%"
          % coverage_over_divisions(calibration, inputs["held-out synthetic"]))

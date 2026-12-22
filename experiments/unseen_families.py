"""Manifold families and densities absent from the prior, at two sets of dimensions, and two chaotic attractors."""
import numpy as np
import pandas as pd
import skdim
from sklearn.metrics import roc_auc_score

from common import parser, path, save, load_model
from lidpfn.classical_estimators import danco_reused, l2n2, fci, geomle
from lidpfn.families import unseen_set, further_unseen_set
from lidpfn.model import three_choice_statistics
from lidpfn.metrics import relative_error

SEEDS = (201, 202, 203, 204)


def estimates(x):
    out = {}
    for name, f in (("TwoNN", lambda: skdim.id.TwoNN().fit(x).dimension_),
                    ("MLE", lambda: skdim.id.MLE().fit(x, n_neighbors=20).dimension_),
                    ("GRIDE", lambda: skdim.id.GRIDE(n1=4).fit(x).dimension_),
                    ("L2N2", lambda: l2n2(x)),
                    ("MiND-ML", lambda: skdim.id.MiND_ML(D=100).fit(x).dimension_),
                    ("TLE", lambda: skdim.id.TLE().fit(x).dimension_),
                    ("FCI", lambda: fci(x)),
                    ("GeoMLE", lambda: geomle(np.unique(x, axis=0)))):
        try:
            out[name] = float(f())
        except Exception:
            out[name] = float("nan")
    return out


if __name__ == "__main__":
    args = parser(__doc__).parse_args()
    model = load_model(args)
    rows = []
    n = 500 if args.quick else 2500
    first, second = unseen_set(n), further_unseen_set(n)
    if args.quick:
        first, second = first[::6] + first[-2:], second[::9]
    families = [(f, d, g, 1) for f, d, g in first] + [(f, d, g, 2) for f, d, g in second]
    for family, d, gen, part in families:
        for seed in SEEDS[:1] if args.quick else SEEDS:
            x = gen(np.random.default_rng(seed * 1000 + int(10 * d)))
            f3 = three_choice_statistics(x)
            r = model.from_statistics(f3, 0.9)
            rows.append(dict(family=family, d=d, part=part, sample=seed, D=x.shape[1], F3=f3, DANCo=danco_reused(x), **estimates(x), **{"LID-PFN": r["estimate"]},
                             lower=r["lower"], upper=r["upper"], log_error_size=r["log_error_size"]))
        print(family, d, flush=True)
    save(rows, path(args, "results", "unseen_families.pkl"))
    t = pd.DataFrame(rows)
    t["covered"] = (t.lower <= t.d) & (t.d <= t.upper)
    names = ["LID-PFN", "TwoNN", "MLE", "GRIDE", "L2N2", "MiND-ML", "TLE", "FCI", "GeoMLE", "DANCo"]
    everything = t[~t.family.isin(["Lorenz attractor", "Henon map"])].copy()
    manifolds = everything[everything.part == 1].copy()
    for e in names:
        manifolds[e + "_err"] = 100 * relative_error(manifolds[e], manifolds.d)
    manifolds["range"] = pd.cut(manifolds.d, [0, 6, 12, 100], labels=["d<=6", "6<d<=12", "d>12"])
    table = manifolds.groupby("range", observed=True)[[e + "_err" for e in names] + ["covered"]].mean()
    table.loc["all"] = manifolds[[e + "_err" for e in names] + ["covered"]].mean()
    table.round(3).to_csv(path(args, "results", "unseen_families.csv"))
    print(table.round(2).to_string())
    for label, m in (("first set of dimensions", everything[everything.part == 1]), ("both sets of dimensions", everything)):
        large = np.asarray(100 * relative_error(m["LID-PFN"], m.d) > 20, int)
        print("%s: coverage of the 90%% intervals %.1f%%" % (label, 100 * m.covered.mean()))
        if len(np.unique(large)) == 2:
            print("  area under the ROC curve of the interval width for errors above 20%%: %.3f" % roc_auc_score(large, m.log_error_size))
    print(t[t.family.isin(["Lorenz attractor", "Henon map"])].groupby("family")[names + ["lower", "upper"]].mean().round(3).to_string())
    # up to dimension 12: paired difference to TwoNN, with intervals over manifolds and over families
    small = everything[everything.d <= 12].copy()
    for e in names:
        small[e + "_err"] = 100 * relative_error(small[e], small.d)
    per = small.groupby(["part", "family", "d"])[[e + "_err" for e in names]].mean().reset_index()
    rows = []
    for part, g in (("first set", per[per.part == 1]), ("further dimensions", per[per.part == 2]), ("both", per)):
        diff = (g["LID-PFN_err"] - g["TwoNN_err"]).values
        rng = np.random.default_rng(0)
        boot = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(4000)]
        by_family = [d.values for _, d in pd.Series(diff).groupby(g.family.values)]
        over = [np.concatenate([by_family[i] for i in rng.integers(0, len(by_family), len(by_family))]).mean() for _ in range(4000)]
        rows.append(dict(manifolds=part, n=len(g), difference_to_TwoNN=diff.mean(), low=np.quantile(boot, 0.025), high=np.quantile(boot, 0.975),
                         low_over_families=np.quantile(over, 0.025), high_over_families=np.quantile(over, 0.975),
                         **{e: g[e + "_err"].mean() for e in names}))
    pd.DataFrame(rows).round(3).to_csv(path(args, "results", "unseen_families_up_to_12.csv"), index=False)
    print(pd.DataFrame(rows).round(2).to_string(index=False))

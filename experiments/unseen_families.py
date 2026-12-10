"""Manifold families and densities absent from the prior and from the benchmark, and two chaotic attractors."""
import numpy as np
import pandas as pd
import skdim
from sklearn.metrics import roc_auc_score

from common import parser, path, save, load_model
from lidpfn.baselines import l2n2, fci
from lidpfn.families import unseen_set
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
                    ("FCI", lambda: fci(x))):
        try:
            out[name] = float(f())
        except Exception:
            out[name] = float("nan")
    return out


if __name__ == "__main__":
    args = parser(__doc__).parse_args()
    model = load_model(args)
    rows = []
    families = unseen_set(500 if args.quick else 2500)
    if args.quick:
        families = families[::6] + families[-2:]
    for family, d, gen in families:
        for seed in SEEDS[:1] if args.quick else SEEDS:
            x = gen(np.random.default_rng(seed * 1000 + int(10 * d)))
            r = model.from_statistics(three_choice_statistics(x), 0.9)
            rows.append(dict(family=family, d=d, sample=seed, D=x.shape[1], **estimates(x), **{"LID-PFN": r["estimate"]},
                             lower=r["lower"], upper=r["upper"], log_sigma=r["log_sigma"]))
        print(family, d, flush=True)
    save(rows, path(args, "results", "unseen_families.pkl"))
    t = pd.DataFrame(rows)
    t["covered"] = (t.lower <= t.d) & (t.d <= t.upper)
    names = ["LID-PFN", "TwoNN", "MLE", "GRIDE", "L2N2", "MiND-ML", "TLE", "FCI"]
    manifolds = t[~t.family.isin(["Lorenz attractor", "Henon map"])].copy()
    for e in names:
        manifolds[e + "_err"] = 100 * relative_error(manifolds[e], manifolds.d)
    manifolds["range"] = pd.cut(manifolds.d, [0, 6, 12, 100], labels=["d<=6", "6<d<=12", "d>12"])
    table = manifolds.groupby("range", observed=True)[[e + "_err" for e in names] + ["covered"]].mean()
    table.loc["all"] = manifolds[[e + "_err" for e in names] + ["covered"]].mean()
    table.round(3).to_csv(path(args, "results", "unseen_families.csv"))
    print(table.round(2).to_string())
    large = (manifolds["LID-PFN_err"] > 20).astype(int)
    if large.nunique() == 2:
        print("manifold families: coverage of the 90%% intervals %.1f%%, area under the ROC curve of the interval width for errors above 20%%: %.3f"
              % (100 * manifolds.covered.mean(), roc_auc_score(large, manifolds.log_sigma)))
    print(t[t.family.isin(["Lorenz attractor", "Henon map"])].groupby("family")[names + ["lower", "upper"]].mean().round(3).to_string())

"""Single models trained without strongly stretched manifolds, with lower weights of them or with another distribution of the dimension.

The errors are averaged over the seeds; the simulated systems are averaged over the systems.
"""
import numpy as np
import pandas as pd
import lightgbm as lgb

from common import parser, path, load, load_manifolds, DIVISION
from components import test_sets
from lidpfn.metrics import relative_error
from lidpfn.model import model_inputs


def weights(y, kind):
    """Weights that make d or log d uniform."""
    w = 1.0 / np.bincount(y.astype(int), minlength=int(y.max()) + 1)[y.astype(int)]
    if kind == "uniform log d":
        w = w / y
    return w / w.mean()


def fit(tr, va, seed, w=None, w_val=None):
    x, c = model_inputs(tr["F"])
    xv, cv = model_inputs(va["F"])
    g = lgb.LGBMRegressor(objective="l1", n_estimators=5000, learning_rate=0.03, num_leaves=31, min_child_samples=20, subsample=0.8,
                          subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, n_jobs=1, verbose=-1, random_state=seed)
    return g.fit(x, np.log(tr["Y"]) - c, sample_weight=w, eval_set=[(xv, np.log(va["Y"]) - cv)], eval_metric="l1",
                 eval_sample_weight=None if w_val is None else [w_val], callbacks=[lgb.early_stopping(200, verbose=False)])


def all_sets(args):
    out = {k: v for k, v in test_sets(args).items() if not k.startswith("unseen")}
    unseen = [(r["family"], r["d"], r["F3"]) for r in load(path(args, "results", "unseen_families.pkl"))
              if r["family"] not in ("Lorenz attractor", "Henon map")]
    unseen += [(r["family"], r["d"], r["F3"]) for r in load(path(args, "results", "further_test_sets.pkl"))
               if r["data"] == "unseen families, d from 16 to 32"]
    out["unseen, d up to 12"] = [u for u in unseen if u[1] <= 12]
    out["unseen, d above 12"] = [u for u in unseen if u[1] > 12]
    for r in load(path(args, "results", "simulated_systems.pkl")):
        if r["noise"] == 0:
            out.setdefault(r["system"], []).append((r["system"], r["d"], r["F3"]))
    return out


if __name__ == "__main__":
    args = parser(__doc__).parse_args()
    folder = path(args, "training", "")
    tr, va, te = load_manifolds(folder, DIVISION["train"]), load_manifolds(folder, [DIVISION["stopping"]]), load_manifolds(folder, [DIVISION["test"]])
    cp = load_manifolds(folder, [DIVISION["comparison"]])
    keep = tr["stretch"] != "strong"
    sets, rows = {k: v for k, v in all_sets(args).items() if v}, []
    systems = sorted({r["system"] for r in load(path(args, "results", "simulated_systems.pkl"))})
    for seed in range(1 if args.quick else 3):
        for name in ("full prior", "without strong stretching", "strong stretching, weight 0.5", "strong stretching, weight 0.3",
                     "strong stretching, weight 0.15", "uniform log d", "uniform d"):
            part = {k: v[keep] for k, v in tr.items()} if name == "without strong stretching" else tr
            w = (None, None)
            if name.startswith("uniform"):
                w = weights(tr["Y"], name), weights(va["Y"], name)
            if "weight" in name:
                w = [np.where(p["stretch"] == "strong", float(name.split()[-1]), 1.0) for p in (tr, va)]
                w = [v / v.mean() for v in w]
            g = fit(part, va, seed, *w)
            row = dict(training=name, seed=seed)
            for label, items in sets.items():
                row[label] = 100 * np.mean([abs(np.exp((c + g.predict(x)).mean()) - d) / d for d, (x, c) in ((d, model_inputs(f3)) for _, d, f3 in items)])
            x, c = model_inputs(te["F"])
            row["held-out synthetic"] = 100 * relative_error(np.exp(c + g.predict(x)), te["Y"]).mean()
            x, c = model_inputs(cp["F"])
            row["further synthetic"] = 100 * relative_error(np.exp(c + g.predict(x)), cp["Y"]).mean()
            row["simulated systems"] = np.mean([row[s] for s in systems])
            rows.append(row)
            print(seed, name, flush=True)
    t = pd.DataFrame(rows).drop(columns="seed").groupby("training", sort=False).mean()
    t.round(3).to_csv(path(args, "results", "prior_composition.csv"))
    print(t.round(1).T.to_string())

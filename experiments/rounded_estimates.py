"""Estimates of LID-PFN, L2N2 and TwoNN rounded to the nearest integer on all test sets."""
import os
import numpy as np
import pandas as pd

from common import parser, path, load, BENCH_TEST_SEEDS

NAMES = ["LID-PFN", "L2N2", "TwoNN"]


def collect(args):
    """Table for each test set with the columns d, unit (manifold, base image or system) and the three estimates."""
    def table(rows, unit):
        return pd.DataFrame([dict(d=r["d"], unit=unit(r), **{e: r[e] for e in NAMES}) for r in rows])

    def stored(name):
        fn = path(args, "results", name)
        return load(fn) if os.path.exists(fn) else []

    sets = {"benchmark": table([r for r in stored("benchmark.pkl") if r["seed"] in BENCH_TEST_SEEDS], lambda r: r["manifold"])}
    rep = pd.DataFrame(stored("replicates.pkl"))
    for (setting, n, sigma), g in rep.groupby(["setting", "N", "sigma"]):
        if setting != "Gaussian noise" and (setting == "N" or sigma > 0):
            sets["%s, N = %d, noise %g" % (setting, n, sigma)] = table(g.to_dict("records"), lambda r: r["manifold"])

    def image_unit(r):
        return ("obj" if r["source"] == "coil" else "") + str(r["base"])

    images = {k: [r for r in stored("images_%s.pkl" % k) if r["split"] == "test"] for k in ("balanced", "further_bases", "original_range")}
    sets["images, balanced"] = table(images["balanced"] + images["further_bases"], image_unit)
    sets["images, original range"] = table(images["original_range"], image_unit)
    sets["images, all"] = table(sum(images.values(), []), image_unit)
    unseen = [r for r in stored("unseen_families.pkl") if r["family"] not in ("Lorenz attractor", "Henon map")]
    sets["unseen families, d up to 12"] = table([r for r in unseen if r["d"] <= 12], lambda r: (r["family"], r["d"]))
    sets["unseen families"] = table(unseen, lambda r: (r["family"], r["d"]))
    sets["simulated systems"] = table([r for r in stored("simulated_systems.pkl") if r["noise"] == 0], lambda r: (r["system"], r["d"]))
    return {k: v for k, v in sets.items() if len(v)}


def ratio(err, unit, other, n_boot=4000):
    """Ratio of the mean errors with a 95% bootstrap interval over the units."""
    s = err.groupby(unit.astype(str).values)[["LID-PFN", other]].sum().values
    pick = np.random.default_rng(0).integers(0, len(s), (n_boot, len(s)))
    q = s[pick].sum(1)
    q = q[:, 0] / np.maximum(q[:, 1], 1e-12)
    return s[:, 0].sum() / max(s[:, 1].sum(), 1e-12), np.quantile(q, 0.025), np.quantile(q, 0.975)


if __name__ == "__main__":
    args = parser(__doc__).parse_args()
    rows = []
    for label, t in collect(args).items():
        for kind in ("rounded", "unrounded"):
            est = np.maximum(1, np.floor(t[NAMES] + 0.5)) if kind == "rounded" else t[NAMES]
            err = est.sub(t.d, axis=0).abs().div(t.d, axis=0) * 100
            row = dict(data=label, estimate=kind, n=len(t), **err.mean().to_dict())
            for e in NAMES[1:]:
                row["ratio to " + e], row["low, " + e], row["high, " + e] = ratio(err, t.unit, e)
            if kind == "rounded":
                row.update({"correct, " + e: 100 * float((est[e] == t.d).mean()) for e in NAMES})
            rows.append(row)
    out = pd.DataFrame(rows)
    out.round(3).to_csv(path(args, "results", "rounded_estimates.csv"), index=False)
    print(out.round(2).to_string(index=False))

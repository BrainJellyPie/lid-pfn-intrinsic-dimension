"""Image manifolds rendered from photographs, COIL-100 objects and MNIST digits (balanced and original-range sets)."""
import os
import numpy as np
import pandas as pd

from common import parser, path, save, load, load_model, lidpfn_columns
from lidpfn import images as im
from lidpfn.classical_estimators import classical_estimates
from lidpfn.model import three_choice_statistics
from lidpfn.metrics import summary

VALIDATION_BASES = [("photo", "camera"), ("photo", "coins"), ("coil", "10"), ("mnist", "0")]
TEST_BASES = ([("photo", k) for k in ["astronaut", "coffee", "chelsea", "rocket", "brick", "gravel", "hubble_deep_field"]]
              + [("coil", k) for k in ["12", "13", "14", "16", "17"]] + [("mnist", "1"), ("mnist", "2")])
SETS = {
    "balanced": dict(k_param=[2, 4, 6, 8, 10, 12], k_deform=[4, 8, 12, 16, 20, 24], offsets=(5000, 5777), danco=100),
    "further_bases": dict(k_param=[2, 4, 6, 8, 10, 12], k_deform=[4, 8, 12, 16, 20, 24], offsets=(None, 9777), danco=None),
    "original_range": dict(k_param=[1, 2, 3, 4, 5, 6, 8, 10, 12], k_deform=[4, 8, 12, 16, 20, 24], offsets=(0, 777), danco=100),
}
FURTHER_BASES = ([("photo", k) for k in ["grass", "moon", "clock", "retina", "immunohistochemistry", "cell", "motorcycle"]]
                 + [("coil", k) for k in ["1", "11", "15", "18", "19"]] + [("mnist", "3"), ("mnist", "4")])
N_IMAGES = 2000


def specification(options, quick=False):
    spec = []
    parts = (("validation", VALIDATION_BASES, options["offsets"][0]), ("test", TEST_BASES, options["offsets"][1]))
    if options["offsets"][0] is None:
        parts = (("test", FURTHER_BASES, options["offsets"][1]),)
    for split, bases, off in parts:
        for bi, (kind, key) in enumerate(bases):
            if quick and bi not in (0, len(bases) - 1):
                continue
            for k in options["k_param"]:
                spec.append((split, kind, key, "param", min(k, 11) if kind == "mnist" else k, off + 1000 * bi + 10 * k + 1))
            for k in options["k_deform"]:
                spec.append((split, kind, key, "deform", k, off + 1000 * bi + 10 * k + 2))
    return spec


if __name__ == "__main__":
    p = parser(__doc__)
    p.add_argument("--data", required=True, help="folder with coil-100/obj*__0.png and t10k-images-idx3-ubyte.gz")
    p.add_argument("--set", choices=list(SETS), default="balanced")
    args = p.parse_args()
    options = SETS[args.set]
    model = load_model(args)
    rows, current = [], None
    spec = specification(options, args.quick)
    if args.quick:
        spec = [s for s in spec if s[4] in (2, 4)]
    for split, kind, key, family, k, seed in spec:
        if current != (kind, key):
            rend = im.Renderer(*im.load_base(kind, key, args.data))
            current = (kind, key)
        rng = np.random.default_rng(seed)
        pool = [g for g in im.PARAMS if not (kind == "mnist" and g == "gamma")]
        x, info = im.make_manifold(rend, family, k, 300 if args.quick else N_IMAGES, rng, pool=pool, balanced=(args.set != "original_range"))
        x = np.unique(x.astype(np.float32), axis=0).astype(np.float64)
        skip = ("DANCo",) if (options["danco"] is None or args.quick) else ()
        est, _ = classical_estimates(x, danco_max_dim=options["danco"], skip=skip)
        f3 = three_choice_statistics(x)
        rows.append(dict(split=split, source=kind, base=key, family=family, d=k, N=len(x), D=x.shape[1],
                         condition_number=info["condition_number"], F3=f3, **est, **lidpfn_columns(model, f3)))
        print(split, kind, key, family, k, "LID-PFN %.2f" % rows[-1]["LID-PFN"], flush=True)
    save(rows, path(args, "results", "images_%s.pkl" % args.set))
    t = pd.DataFrame(rows)
    test = t[t.split == "test"].reset_index(drop=True)
    names = [c for c in test.columns if c not in ("split", "source", "base", "family", "d", "N", "D", "condition_number", "F3",
                                                 "lower", "upper", "log_error_size")]
    s = summary(test[names], test.d.values, clusters=(test.source + ":" + test.base).values)
    s.round(3).to_csv(path(args, "results", "images_%s_summary.csv" % args.set))
    print(s.round(2).to_string())

    # errors by source, type and condition number
    lid = ["LID-PFN", "TwoNN", "TLE", "L2N2", "MLE"] + (["DANCo"] if "DANCo" in test else [])
    e = test[lid].apply(lambda c: 100 * (c - test.d).abs() / test.d)
    bins = pd.cut(test.condition_number, [0, 5, 20, 100, np.inf], labels=["<5", "5-20", "20-100", ">100"])
    groups = pd.concat({"source": e.groupby(test.source).mean(), "type": e.groupby(test.family).mean(),
                        "condition number": e.groupby(bins, observed=True).mean()})
    groups.round(3).to_csv(path(args, "results", "images_%s_groups.csv" % args.set))
    print(groups.round(2).to_string())

    # the balanced set and the further base images together, among nine estimators
    files = [path(args, "results", "images_%s.pkl" % s) for s in ("balanced", "further_bases")]
    if all(os.path.exists(f) for f in files):
        nine = ["LID-PFN", "Anchor", "TwoNN", "TLE", "MADA", "MiND-ML", "GRIDE", "L2N2", "MLE"]
        parts = [pd.DataFrame(load(f)) for f in files]
        parts = [q[q.split == "test"] for q in parts]
        for label, q in (("further_bases", parts[1]), ("both_sets_of_bases", pd.concat(parts))):
            q = q.reset_index(drop=True)
            s = summary(q[nine], q.d.values, clusters=(q.source + ":" + q.base).values)
            s.round(3).to_csv(path(args, "results", "images_%s_nine_estimators.csv" % label))
            print(label + "\n" + s.round(2).to_string())

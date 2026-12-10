"""Image manifolds rendered from photographs, COIL-100 objects and MNIST digits (balanced and original-range sets)."""
import numpy as np
import pandas as pd

from common import parser, path, save, load_model, lidpfn_columns
from lidpfn import images as im
from lidpfn.baselines import classical_estimates
from lidpfn.model import three_choice_statistics
from lidpfn.metrics import summary

VALIDATION_BASES = [("photo", "camera"), ("photo", "coins"), ("coil", "10"), ("mnist", "0")]
TEST_BASES = ([("photo", k) for k in ["astronaut", "coffee", "chelsea", "rocket", "brick", "gravel", "hubble_deep_field"]]
              + [("coil", k) for k in ["12", "13", "14", "16", "17"]] + [("mnist", "1"), ("mnist", "2")])
SETS = {
    "balanced": dict(k_param=[2, 4, 6, 8, 10, 12], k_deform=[4, 8, 12, 16, 20, 24], offsets=(5000, 5777), danco=100),
    "original_range": dict(k_param=[1, 2, 3, 4, 5, 6, 8, 10, 12], k_deform=[4, 8, 12, 16, 20, 24], offsets=(0, 777), danco=None),
}
N_IMAGES = 2000


def specification(cfg, quick=False):
    spec = []
    for split, bases, off in (("validation", VALIDATION_BASES, cfg["offsets"][0]), ("test", TEST_BASES, cfg["offsets"][1])):
        for bi, (kind, key) in enumerate(bases):
            if quick and bi not in (0, len(bases) - 1):
                continue
            for k in cfg["k_param"]:
                spec.append((split, kind, key, "param", min(k, 11) if kind == "mnist" else k, off + 1000 * bi + 10 * k + 1))
            for k in cfg["k_deform"]:
                spec.append((split, kind, key, "deform", k, off + 1000 * bi + 10 * k + 2))
    return spec


if __name__ == "__main__":
    p = parser(__doc__)
    p.add_argument("--data", required=True, help="folder with coil-100/obj*__0.png and t10k-images-idx3-ubyte.gz")
    p.add_argument("--set", choices=list(SETS), default="balanced")
    args = p.parse_args()
    cfg = SETS[args.set]
    model = load_model(args)
    rows, current = [], None
    spec = specification(cfg, args.quick)
    if args.quick:
        spec = [s for s in spec if s[4] in (2, 4)]
    for split, kind, key, family, k, seed in spec:
        if current != (kind, key):
            rend = im.Renderer(*im.load_base(kind, key, args.data))
            current = (kind, key)
        rng = np.random.default_rng(seed)
        pool = [g for g in im.PARAMS if not (kind == "mnist" and g == "gamma")]
        x, info = im.make_manifold(rend, family, k, 300 if args.quick else N_IMAGES, rng, pool=pool, balanced=(args.set == "balanced"))
        x = np.unique(x.astype(np.float32), axis=0).astype(np.float64)
        skip = ("DANCo",) if (cfg["danco"] is None or args.quick) else ()
        est, _ = classical_estimates(x, danco_max_dim=cfg["danco"], skip=skip)
        f3 = three_choice_statistics(x)
        rows.append(dict(split=split, source=kind, base=key, family=family, d=k, N=len(x), D=x.shape[1],
                         condition_number=info["condition_number"], F3=f3, **est, **lidpfn_columns(model, f3)))
        print(split, kind, key, family, k, "LID-PFN %.2f" % rows[-1]["LID-PFN"], flush=True)
    save(rows, path(args, "results", "images_%s.pkl" % args.set))
    t = pd.DataFrame(rows)
    test = t[t.split == "test"].reset_index(drop=True)
    names = [c for c in test.columns if c not in ("split", "source", "base", "family", "d", "N", "D", "condition_number", "F3",
                                                 "lower", "upper", "log_sigma")]
    s = summary(test[names], test.d.values, clusters=(test.source + ":" + test.base).values)
    s.round(3).to_csv(path(args, "results", "images_%s_summary.csv" % args.set))
    print(s.round(2).to_string())

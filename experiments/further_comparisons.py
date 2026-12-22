"""GeoMLE on small samples, under noise and on images; the median of the classical estimates; the likelihood interval of TwoNN."""
import os
import numpy as np
import pandas as pd
from scipy.stats import gamma
from sklearn.neighbors import NearestNeighbors

from common import parser, path, load, benchmark_samples, BENCH_TEST_SEEDS
from lidpfn import images as im
from lidpfn.classical_estimators import geomle
from real_images import SETS, specification, N_IMAGES

CLASSICAL = ["lPCA", "MLE", "TwoNN", "CorrInt", "FisherS", "MADA", "KNN", "MiND-ML", "MOM", "TLE", "GRIDE", "DANCo", "L2N2"]
LEVELS = (0.68, 0.8, 0.9, 0.95)


def two_nn_interval(x, level):
    """Interval of the Gamma distribution of d given the ratios of the two nearest-neighbor distances of all points."""
    x = np.unique(x, axis=0)
    r = NearestNeighbors(n_neighbors=3).fit(x).kneighbors(x)[0]
    s, n = np.log(r[:, 2] / r[:, 1]).sum(), len(x)
    return gamma.ppf((1 - level) / 2, n) / s, gamma.ppf((1 + level) / 2, n) / s


def image_sets(args, name):
    current = None
    for split, kind, key, family, k, seed in specification(SETS[name], args.quick):
        if split != "test" or (args.quick and k not in (2, 4)):
            continue
        if current != (kind, key):
            rend, current = im.Renderer(*im.load_base(kind, key, args.data)), (kind, key)
        pool = [g for g in im.PARAMS if not (kind == "mnist" and g == "gamma")]
        x, _ = im.make_manifold(rend, family, k, 300 if args.quick else N_IMAGES, np.random.default_rng(seed), pool=pool,
                                balanced=(name != "original_range"))
        yield k, np.unique(x.astype(np.float32), axis=0).astype(np.float64)


if __name__ == "__main__":
    p = parser(__doc__)
    p.add_argument("--data", required=True, help="folder with the COIL-100 and MNIST images, as in real_images.py")
    args = p.parse_args()
    limit = 4 if args.quick else None
    sets = {"300 points": [(d, x) for _, d, x in benchmark_samples(11, 300, limit=limit)],
            "noise 0.05": [(d, x) for _, d, x in benchmark_samples(13, 2500, 0.05, limit=limit)],
            "benchmark": [(d, x) for s in (BENCH_TEST_SEEDS[:1] if args.quick else BENCH_TEST_SEEDS)
                          for _, d, x in benchmark_samples(s, 2500, limit=limit)]}
    rows = []
    for name in list(sets) + ["balanced", "further_bases", "original_range"]:
        data = sets[name] if name in sets else image_sets(args, name)
        g, cov = [], []
        for d, x in data:
            if name != "benchmark":
                g.append(100 * abs(geomle(x) - d) / d)
            iv = [two_nn_interval(x, lv) for lv in LEVELS]
            cov.append([lo <= d <= hi for lo, hi in iv])
        rows.append(dict(data=name, n=len(cov), GeoMLE=np.mean(g) if g else np.nan,
                         **{"TwoNN interval %d%%" % round(100 * lv): 100 * c for lv, c in zip(LEVELS, np.mean(cov, axis=0))}))
        print(name, flush=True)
    t = pd.DataFrame(rows).set_index("data")
    for name, fn in (("benchmark", "benchmark.pkl"), ("balanced", "images_balanced.pkl"),
                     ("further_bases", "images_further_bases.pkl"), ("original_range", "images_original_range.pkl")):
        full = path(args, "results", fn)
        if not os.path.exists(full):
            continue
        r = pd.DataFrame(load(full))
        r = r[r.seed.isin(BENCH_TEST_SEEDS)] if name == "benchmark" else r[r.split == "test"]
        use = [c for c in CLASSICAL if c in r]
        t.loc[name, "median of the classical estimates"] = 100 * ((r[use].median(axis=1) - r.d).abs() / r.d).mean()
    t.round(3).to_csv(path(args, "results", "further_comparisons.csv"))
    print(t.round(2).to_string())

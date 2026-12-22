"""MNIST digit classes at four sample sizes, and joined data sets of two digit classes or of a digit class and a cube.

The dimension of the digit classes is not known. In a joined data set, every point consists of a point of the first and an
independent point of the second data set, so its dimension is the sum of the two dimensions.
"""
import gzip
import os
import numpy as np
import pandas as pd

from common import parser, path, save, load_model, lidpfn_columns
from unseen_families import estimates
from system_variants import evaluate
from lidpfn.model import three_choice_statistics

SIZES, REPEATS = (500, 1000, 2000, 4000), 3
JOINED_SAMPLES, CUBES = (801,), (2, 4, 8)
NAMES = ["LID-PFN", "TwoNN", "MiND-ML", "GRIDE", "MLE", "L2N2"]


def read_idx(filename, header):
    with gzip.open(filename, "rb") as fh:
        return np.frombuffer(fh.read(), np.uint8, offset=header)


def scaled(x):
    """Centered data with a total variance of one."""
    x = x - x.mean(0)
    return x / np.sqrt(x.var(0).sum())


def joined_estimates(model, pools, sample, n=2500, cubes=CUBES):
    """Estimates of the single digit classes, of all pairs of classes and of all classes with cubes."""
    parts = [scaled(p[np.random.default_rng([sample, g]).choice(len(p), n, replace=False)]) for g, p in enumerate(pools)]
    alone = [evaluate(model, x) for x in parts]
    rows = []
    for g, x in enumerate(parts):
        for h in range(g + 1, len(parts)):
            y = parts[h][np.random.default_rng([sample, g, h]).permutation(n)]
            r = evaluate(model, np.c_[x, y])
            rows.append(dict(sample=sample, data="two digit classes", first=g, second=h, **{e: r[e] / (alone[g][e] + alone[h][e]) for e in NAMES}))
        for k in cubes:
            r = evaluate(model, np.c_[x, scaled(np.random.default_rng([sample, g, k, 1]).random((n, k)))])
            rows.append(dict(sample=sample, data="digit class and cube", first=g, second=k, **{e: r[e] / (alone[g][e] + k) for e in NAMES}))
    return rows


if __name__ == "__main__":
    p = parser(__doc__)
    p.add_argument("--data", required=True, help="folder with train-images-idx3-ubyte.gz and train-labels-idx1-ubyte.gz")
    args = p.parse_args()
    model = load_model(args)
    images = read_idx(os.path.join(args.data, "train-images-idx3-ubyte.gz"), 16).reshape(-1, 784)
    labels = read_idx(os.path.join(args.data, "train-labels-idx1-ubyte.gz"), 8)
    rows = []
    for digit in range(2 if args.quick else 10):
        pool = images[labels == digit].astype(np.float64) / 255.0
        for n in SIZES[:2] if args.quick else SIZES:
            for rep in range(1 if args.quick else REPEATS):
                x = pool[np.random.default_rng(digit * 100 + rep).choice(len(pool), n, replace=False)]
                f3 = three_choice_statistics(x)
                rows.append(dict(digit=digit, N=n, repeat=rep, **estimates(x), **lidpfn_columns(model, f3)))
        print(digit, flush=True)
    save(rows, path(args, "results", "digits.pkl"))
    t = pd.DataFrame(rows).drop(columns=["log_error_size", "Anchor"])
    t.groupby(["digit", "N"]).mean().round(3).to_csv(path(args, "results", "digits.csv"))
    print(t.groupby("N").mean().round(2).to_string())

    pools = [images[labels == digit].astype(np.float64) / 255.0 for digit in range(2 if args.quick else 10)]
    joined = []
    for sample in JOINED_SAMPLES:
        joined += joined_estimates(model, pools, sample, *((400, (2,)) if args.quick else ()))
    j = pd.DataFrame(joined)
    j.round(4).to_csv(path(args, "results", "joined_digits.csv"), index=False)
    print("ratio of the joined to the summed dimension")
    print(j.groupby("data")[NAMES].mean().round(2).to_string())
    print("mean absolute deviation from one (%)")
    print(j.groupby("data")[NAMES].agg(lambda v: 100 * (v - 1).abs().mean()).round(1).to_string())

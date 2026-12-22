"""Ratio estimate at every neighborhood size, divided by the true dimension, for five types of manifolds (Supplementary Fig. 1)."""
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from common import parser, path, load_model
from lidpfn.model import three_choice_statistics
from lidpfn.statistics import KS_RATIO

TYPES = ("flat", "curved", "uneven density", "noise", "300 points")
FIRST_RATIO = 12                # position of the first ratio estimate among the statistics


def sample(kind, d, rng):
    n = 300 if kind == "300 points" else 2500
    u = rng.random((n, d))
    if kind == "uneven density":
        u = u ** 3
    x = np.c_[u, np.zeros((n, d))]
    if kind == "curved":
        x = np.c_[u, 0.2 * np.sin(4 * np.pi * u)]
    if kind == "noise":
        r = np.median(NearestNeighbors(n_neighbors=2).fit(x).kneighbors(x)[0][:, 1])
        x = x + rng.standard_normal(x.shape) * 0.3 * r / np.sqrt(2 * d)
    return x


if __name__ == "__main__":
    args = parser(__doc__).parse_args()
    model, rows = load_model(args), []
    lengths = {"flat": 4, "curved": 6, "uneven density": 6, "noise": 5, "300 points": 5}        # part of the seeds
    for d in (3,) if args.quick else (3, 20):
        for kind in TYPES:
            f = np.array([three_choice_statistics(sample(kind, d, np.random.default_rng([s, d, lengths[kind]]))) for s in range(2 if args.quick else 10)])
            curve = np.exp(f[:, :, FIRST_RATIO:FIRST_RATIO + 2 * len(KS_RATIO):2].mean(axis=1)).mean(axis=0) / d
            own = np.mean([model.from_statistics(g)["estimate"] for g in f]) / d
            rows.append(dict(d=d, type=kind, **{"k=%d" % k: v for k, v in zip(KS_RATIO, curve)}, **{"LID-PFN": own}))
    t = pd.DataFrame(rows)
    t.round(4).to_csv(path(args, "results", "statistics_by_scale.csv"), index=False)
    print(t.round(2).to_string(index=False))

"""Products of Cantor sets, whose dimension is not an integer: m log 2 / log(1/r) for m sets of contraction ratio r."""
import numpy as np
import pandas as pd

from common import parser, path, load_model
from system_variants import NAMES, evaluate
from lidpfn.metrics import relative_error

RATIOS = (0.3, 0.35, 0.4, 0.45, 0.5)


def cantor_product(n, sets, ratio, rng, digits=24):
    """Random points of a product of Cantor sets, rotated into 2 * sets + 1 variables."""
    b = rng.integers(0, 2, (n, sets, digits))
    x = (b * ((1 - ratio) * ratio ** np.arange(digits))).sum(axis=2)
    q, _ = np.linalg.qr(rng.standard_normal((2 * sets + 1, 2 * sets + 1)))
    return np.c_[x, np.zeros((n, sets + 1))] @ q


if __name__ == "__main__":
    args = parser(__doc__).parse_args()
    model, rows = load_model(args), []
    for s in (801,) if args.quick else (801, 802, 803, 804):
        for m in (1, 4) if args.quick else range(1, 9):
            for r in RATIOS[::4] if args.quick else RATIOS:
                x = cantor_product(400 if args.quick else 2500, m, r, np.random.default_rng([s, m, int(100 * r)]))
                rows.append(dict(sets=m, ratio=r, sample=s, d=m * np.log(2) / np.log(1 / r), **evaluate(model, x)))
        print(s, flush=True)
    t = pd.DataFrame(rows)
    table = t.groupby(["sets", "ratio"])[["d"] + NAMES].mean()
    table.round(3).to_csv(path(args, "results", "cantor_products.csv"))
    print(table.round(2).to_string())
    print("mean relative error (%)", {e: round(100 * float(relative_error(t[e], t.d).mean()), 1) for e in NAMES})

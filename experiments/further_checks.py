"""Correction on flat, uniformly sampled cubes (Supplementary Table 1) and variation over choices of center points
(Supplementary Table 28)."""
import numpy as np
import pandas as pd

from common import parser, path, load_model, benchmark_samples
from lidpfn.model import three_choice_statistics
from lidpfn.statistics import distance_statistics

if __name__ == "__main__":
    args = parser(__doc__).parse_args()
    model = load_model(args)

    rng = np.random.default_rng(5)
    rows = []
    for d in (1, 2, 3, 4, 5, 6):
        for n in (2500, 6000):
            r = model.from_statistics(three_choice_statistics(rng.random((n, d))))
            rows.append(dict(d=d, N=n, estimate=r["estimate"], anchor=r["anchor"],
                             correction_pct=100 * (r["estimate"] / r["anchor"] - 1)))
    cubes = pd.DataFrame(rows)
    cubes.round(4).to_csv(path(args, "results", "flat_cubes.csv"), index=False)
    print(cubes.round(3).to_string(index=False))

    n_choices = 6 if args.quick else 30
    rows = []
    for name, d, x in benchmark_samples(3, 2500, limit=4 if args.quick else None):
        log_est = model.log_estimate(np.array([distance_statistics(x, seed=100 + s) for s in range(n_choices)]))
        for m in (1, 3, 10):
            if n_choices // m < 2:
                continue
            groups = np.exp(log_est[: (n_choices // m) * m].reshape(-1, m).mean(axis=1))
            rows.append(dict(manifold=name, d=d, choices_averaged=m, relative_sd_pct=100 * groups.std() / groups.mean()))
    var = pd.DataFrame(rows)
    var.round(4).to_csv(path(args, "results", "center_point_variation.csv"), index=False)
    print(var.groupby("choices_averaged").relative_sd_pct.agg(["median", "max"]).round(2).to_string())

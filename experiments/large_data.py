"""Benchmark manifolds with 10,000 and 20,000 points: LID-PFN on random subsets and on all points."""
import pandas as pd
import skdim

from common import parser, path, save, load_model, benchmark_samples
from lidpfn.classical_estimators import l2n2
from lidpfn.model import three_choice_statistics
from lidpfn.metrics import relative_error

if __name__ == "__main__":
    args = parser(__doc__).parse_args()
    model = load_model(args)
    rows = []
    for n in (10000,) if args.quick else (10000, 20000):
        for seed in (301,) if args.quick else (301, 302):
            for name, d, x in benchmark_samples(seed, n, unique=False, limit=3 if args.quick else None):
                subsets = model.estimate(x, seed=seed)
                direct = model.from_statistics(three_choice_statistics(x))["estimate"]
                rows.append(dict(N=n, sample=seed, manifold=name, d=d, lower=subsets["lower"], upper=subsets["upper"],
                                 **{"LID-PFN, subsets": subsets["estimate"], "LID-PFN, direct": direct},
                                 TwoNN=float(skdim.id.TwoNN().fit(x).dimension_),
                                 MLE=float(skdim.id.MLE().fit(x, n_neighbors=20).dimension_),
                                 GRIDE=float(skdim.id.GRIDE(n1=4).fit(x).dimension_), L2N2=l2n2(x)))
            print(n, seed, flush=True)
    save(rows, path(args, "results", "large_data.pkl"))
    t = pd.DataFrame(rows)
    t["covered"], t["width"] = (t.lower <= t.d) & (t.d <= t.upper), t.upper / t.lower
    print(t.groupby("N").agg(coverage=("covered", "mean"), width=("width", "median")).round(3).to_string())
    names = ["LID-PFN, subsets", "LID-PFN, direct", "TwoNN", "MLE", "GRIDE", "L2N2"]
    for e in names:
        t[e] = 100 * relative_error(t[e], t.d)
    print(t.groupby("N")[names].mean().round(2).to_string())
    t.groupby("N")[names].mean().round(3).to_csv(path(args, "results", "large_data.csv"))

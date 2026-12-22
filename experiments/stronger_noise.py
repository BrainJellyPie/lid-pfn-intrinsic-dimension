"""Prior extended to stronger noise: five models trained on the main prior and further noisy manifolds, tested under Gaussian noise."""
import numpy as np
import pandas as pd

from common import parser, path, save, load, load_manifolds, benchmark_samples, DIVISION, BENCH_TEST_SEEDS
from lidpfn.model import fit_member, model_inputs, three_choice_statistics
from lidpfn.prior import sample_manifold
from lidpfn.statistics import distance_statistics

SEEDS, SIZE, HELD_BACK = (70000, 70001), 2750, 500
SAMPLES, LEVELS = (13, 101, 102, 103, 104), (0.0145, 0.05)


def noisy_manifolds(seed, size):
    """Manifolds of the main prior whose noise fraction is log-uniform between 0.1 and 3."""
    rng = np.random.default_rng(seed)
    f, y = [], []
    for _ in range(size):
        eta = float(np.exp(rng.uniform(np.log(0.1), np.log(3.0))))
        x, d, _ = sample_manifold(rng, noise=eta)
        f.append(distance_statistics(x, seed=0))
        y.append(d)
    return np.array(f), np.array(y)


if __name__ == "__main__":
    args = parser(__doc__).parse_args()
    folder = path(args, "training", "")
    tr, va = load_manifolds(folder, DIVISION["train"]), load_manifolds(folder, [DIVISION["stopping"]])
    parts = [noisy_manifolds(s, 20 if args.quick else SIZE) for s in SEEDS]
    f, y = np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
    back = 10 if args.quick else HELD_BACK
    models = []
    for seed in range(1 if args.quick else 5):
        order = np.random.default_rng(seed).permutation(len(y))
        v, t = order[:back], order[back:]
        models.append(fit_member(np.r_[tr["F"], f[t]], np.r_[tr["Y"], y[t]], np.r_[va["F"], f[v]], np.r_[va["Y"], y[v]], seed=seed))
        print("model", seed, flush=True)

    def estimate(f3):
        x, c = model_inputs(f3)
        return float(np.exp((c + np.mean([g.predict(x) for g in models], axis=0)).mean()))

    rows = [dict(data="benchmark", d=r["d"], estimate=estimate(r["F3"])) for r in load(path(args, "results", "benchmark.pkl"))
            if r["seed"] in BENCH_TEST_SEEDS]
    for s in LEVELS:
        for sample in SAMPLES[:1] if args.quick else SAMPLES:
            for name, d, x in benchmark_samples(sample, 2500, s, unique=False, limit=4 if args.quick else None, noise_type="normal"):
                rows.append(dict(data="Gaussian noise %g" % s, d=d, estimate=estimate(three_choice_statistics(x))))
    r = pd.DataFrame(rows)
    r["error"] = 100 * (r.estimate - r.d).abs() / r.d
    save(rows, path(args, "results", "stronger_noise.pkl"))
    out = pd.DataFrame({"all": r.groupby("data").error.mean(), "d<=6": r[r.d <= 6].groupby("data").error.mean(),
                        "d>6": r[r.d > 6].groupby("data").error.mean()})
    out.round(3).to_csv(path(args, "results", "stronger_noise.csv"))
    print(out.round(2).to_string())

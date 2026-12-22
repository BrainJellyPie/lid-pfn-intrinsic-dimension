"""Curvature-adjusted PCA, expected simplex skewness (ESS), the corrected median FSA estimator and DANCo with the precomputed
calibration on all test sets. The neighborhood size of curvature-adjusted PCA is chosen on the validation sample of the benchmark."""
import itertools
import numpy as np
import pandas as pd
import skdim

from common import parser, path, save, benchmark_samples, BENCH_TEST_SEEDS, BENCH_VALIDATION_SEED
from further_comparisons import image_sets
from further_shapes import SCALABLE, departures
from sample_size_and_noise import SIZE_SEED, NOISE_SEED, REPLICATE_SEEDS
from simulated_systems import SAMPLES
from unseen_families import SEEDS as FAMILY_SAMPLES
from lidpfn.classical_estimators import ca_pca, corrected_fsa, danco_precomputed, ess
from lidpfn.families import high_dimensional_set, unseen_set, further_unseen_set
from lidpfn.systems import SYSTEMS


def test_data(args):
    """(name of the test set, manifold, sample, dimension, points)."""
    q = args.quick
    limit, n = (4, 400) if q else (None, 2500)

    def bench(label, seeds, size, noise=0.0):
        for s in seeds[:1] if q else seeds:
            for name, d, x in benchmark_samples(s, size, noise, limit=limit):
                yield label, name, s, d, x

    yield from bench("validation sample", (BENCH_VALIDATION_SEED,), 2500)
    yield from bench("benchmark", BENCH_TEST_SEEDS, 2500)
    yield from bench("300 points", (SIZE_SEED,) + REPLICATE_SEEDS, 300)
    yield from bench("noise 0.05", (NOISE_SEED,) + REPLICATE_SEEDS, 2500, 0.05)
    for s in SAMPLES[:1] if q else SAMPLES:
        for j, (name, (gen, dims)) in enumerate(SYSTEMS.items()):
            for d in dims[:2] if q else dims:
                yield "simulated systems", name, s, d, gen(n, d, np.random.default_rng([s, j, d]))
    for name, d, gen in (unseen_set(n) + further_unseen_set(n))[:4 if q else None]:
        if name not in ("Lorenz attractor", "Henon map"):
            for s in FAMILY_SAMPLES[:1] if q else FAMILY_SAMPLES:
                yield "unseen families, d %s 12" % ("up to" if d <= 12 else "above"), name, s, d, gen(np.random.default_rng(s * 1000 + int(10 * d)))
    for name, d, gen in high_dimensional_set(500 if q else 2500)[:2 if q else None]:
        for s in FAMILY_SAMPLES[:1] if q else FAMILY_SAMPLES:
            j = [(a, b) for a, b, _ in high_dimensional_set(2)].index((name, d))
            yield "unseen families, d from 16 to 32", name, s, d, gen(np.random.default_rng([s, j, d]))
    for s in (601,) if q else (601, 602):
        for name, ambient in list(SCALABLE.items())[:2 if q else None]:
            for d in (3, 8) if q else (3, 8, 15, 30, 45, 60):
                x = skdim.datasets.BenchmarkManifolds(random_state=s).generate(name=name, n=300 if q else 2500, dim=ambient(d), d=d, noise=0.0)
                yield "benchmark families, further dimensions", name, s, d, np.asarray(x, float)
    for s in (501,) if q else (501, 502, 503, 504):
        for d in (3,) if q else (3, 8, 16, 32):
            for curved, skewed, noisy, small in itertools.product((0, 1), repeat=4):
                rng = np.random.default_rng([s, d, curved, skewed, noisy, small])
                yield ("grid of departures, %s coordinates" % ("skewed" if skewed else "uniform"), "%d%d%d" % (curved, noisy, small), s, d,
                       departures(500 if small else 2500, d, curved, skewed, noisy, rng))
    if args.data:
        for name in ("balanced", "further_bases", "original_range"):
            for i, (d, x) in enumerate(image_sets(args, name)):
                yield "images, " + name, i, 0, d, x


if __name__ == "__main__":
    p = parser(__doc__)
    p.add_argument("--data", default=None, help="folder with the COIL-100 and MNIST images, as in real_images.py; without it, the images are left out")
    args = p.parse_args()
    rows, last = [], None
    for label, name, sample, d, x in test_data(args):
        if label != last:
            last = label
            print(label, flush=True)
        x = np.unique(x, axis=0)
        rows.append(dict(data=label, manifold=name, sample=sample, d=d, ESS=ess(x), **{"corrected FSA": corrected_fsa(x), "DANCo, precomputed": danco_precomputed(x)},
                         **{"k=%d" % k: v for k, v in ca_pca(x).items()}))
    save(rows, path(args, "results", "further_estimators.pkl"))
    t = pd.DataFrame(rows)
    sizes = [c for c in t.columns if c.startswith("k=")]
    e = t[["ESS", "corrected FSA", "DANCo, precomputed"] + sizes].apply(lambda c: 100 * (c - t.d).abs() / t.d)
    table = e.groupby(t.data, sort=False).mean()
    chosen = table.loc["validation sample", sizes].idxmin()
    table.insert(0, "CA-PCA", table[chosen])
    table.round(3).to_csv(path(args, "results", "further_estimators.csv"))
    print("curvature-adjusted PCA, neighborhood size chosen on the validation sample:", chosen)
    print(table.round(1).to_string())

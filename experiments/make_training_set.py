"""Synthetic manifolds from the prior: draw them and store their distance statistics, 1,000 manifolds per file."""
import os
import numpy as np

from common import parser, path, int_list, FIRST_SEED, FILE_SIZE
from lidpfn.prior import sample_manifold
from lidpfn.statistics import distance_statistics
from lidpfn.model import statistics_at_three_choices

PRIORS = {
    "main": dict(folder="training", first_seed=FIRST_SEED, files="0-29,46-59", kwargs=dict()),
    # prior with a fixed GP length scale (no square-root factor) and more frequent, stronger noise
    "fixed_scale": dict(folder="training_fixed_scale", first_seed=50000, files="0-16",
                        kwargs=dict(gp_scale="fixed", noise_prob=0.4, noise_max=0.4)),
}


def draw_manifolds(seed, size, **kwargs):
    rng = np.random.default_rng(seed)
    f, y, meta = [], [], []
    for _ in range(size):
        x, d, m = sample_manifold(rng, **kwargs)
        f.append(distance_statistics(x, seed=int(rng.integers(1 << 30))))
        y.append(d)
        meta.append(m)
    return np.array(f), np.array(y), meta


if __name__ == "__main__":
    p = parser(__doc__)
    p.add_argument("--prior", choices=list(PRIORS), default="main")
    p.add_argument("--files", default=None,
                   help="numbers of the files, such as 0-29,46-59; by default the files used in the article (main 0-29,46-59; fixed_scale 0-16)")
    p.add_argument("--size", type=int, default=None, help="manifolds per file (1,000 in the article)")
    p.add_argument("--three-choice-files", default="58,59",
                   help="files whose statistics are also stored at three choices of center points (calibration and test)")
    args = p.parse_args()
    prior = PRIORS[args.prior]
    size = args.size or (10 if args.quick else FILE_SIZE)
    for c in int_list(args.files or prior["files"]):
        fn = path(args, prior["folder"], "c%03d.npz" % c)
        if not os.path.exists(fn):
            f, y, meta = draw_manifolds(prior["first_seed"] + c, size, **prior["kwargs"])
            np.savez(fn, F=f, Y=y, **{k: [m[k] for m in meta] for k in ("N", "D", "latent", "map", "stretch", "noise")})
            print("synthetic manifolds, file", c, flush=True)
    if args.prior == "main":
        for c in int_list(args.three_choice_files):
            fn = path(args, prior["folder"], "c%03d_three_choices.npz" % c)
            if not os.path.exists(fn):
                f3, y = statistics_at_three_choices(prior["first_seed"] + c, size)
                np.savez(fn, F3=f3, Y=y)
                print("statistics at three choices of center points, file", c, flush=True)

"""Draw synthetic training manifolds from the prior and store their distance statistics in chunks of 1,000."""
import os
import time
import numpy as np

from common import parser, path, int_list, CHUNK_SEED, CHUNK_SIZE
from lidpfn.prior import sample_manifold
from lidpfn.statistics import distance_statistics
from lidpfn.model import regenerate_three_choice

PRIORS = {
    "main": dict(folder="training", seed_base=CHUNK_SEED, chunks="0-29,46-59", kwargs=dict()),
    # prior with a fixed GP length scale (no square-root factor) and more frequent, stronger noise
    "fixed_scale": dict(folder="training_fixed_scale", seed_base=50000, chunks="0-16",
                        kwargs=dict(gp_scale="fixed", noise_prob=0.4, noise_max=0.4)),
}


def make_chunk(seed, size, **kwargs):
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
    p.add_argument("--chunks", default=None,
                   help="chunk indices such as 0-29,46-59; by default the chunks used in the paper (main 0-29,46-59; fixed_scale 0-16)")
    p.add_argument("--size", type=int, default=None, help="manifolds per chunk (1,000 in the paper)")
    p.add_argument("--three-choice-chunks", default="58,59",
                   help="chunks whose statistics are also stored at three choices of center points (calibration, test)")
    args = p.parse_args()
    cfg = PRIORS[args.prior]
    size = args.size or (10 if args.quick else CHUNK_SIZE)
    t0 = time.time()
    for c in int_list(args.chunks or cfg["chunks"]):
        fn = path(args, cfg["folder"], "c%03d.npz" % c)
        if os.path.exists(fn):
            continue
        f, y, meta = make_chunk(cfg["seed_base"] + c, size, **cfg["kwargs"])
        np.savez(fn, F=f, Y=y, **{k: [m[k] for m in meta] for k in ("N", "D", "latent", "map", "stretch", "noise")})
        print("chunk", c, "%.0f s" % (time.time() - t0), flush=True)
    if args.prior == "main":
        for c in int_list(args.three_choice_chunks):
            fn = path(args, cfg["folder"], "c%03d_three_choices.npz" % c)
            if os.path.exists(fn):
                continue
            f3, y = regenerate_three_choice(cfg["seed_base"] + c, size)
            np.savez(fn, F3=f3, Y=y)
            print("three choices, chunk", c, "%.0f s" % (time.time() - t0), flush=True)

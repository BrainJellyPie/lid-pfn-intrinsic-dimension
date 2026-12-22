"""Folders, division of the synthetic manifolds, and functions used by several experiments."""
import argparse
import os
import pickle
import sys

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from lidpfn.model import LIDPFN, three_choice_statistics

FIRST_SEED = 60000            # file c of the synthetic manifolds is drawn with seed FIRST_SEED + c
FILE_SIZE = 1000              # manifolds per file
DIVISION = dict(train=list(range(30)) + list(range(46, 56)), stopping=56, comparison=57, calibration=58, test=59)
BENCH_VALIDATION_SEED = 2
BENCH_TEST_SEEDS = (3, 4, 5, 6)


def parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--work", default=os.path.join(ROOT, "work"), help="folder for generated data, models and results")
    p.add_argument("--quick", action="store_true",
                   help="use a few small data sets, to check the installation; the numbers then differ from the article")
    return p


def path(args, *parts):
    full = os.path.join(args.work, *parts)
    os.makedirs(os.path.dirname(full), exist_ok=True)
    return full


def save(obj, filename):
    with open(filename, "wb") as fh:
        pickle.dump(obj, fh)


def load(filename):
    with open(filename, "rb") as fh:
        return pickle.load(fh)


def load_manifolds(folder, files):
    """Statistics, dimensions and properties of the synthetic manifolds in the numbered files."""
    keys = ("F", "Y", "N", "D", "latent", "map", "stretch", "noise")
    parts = {k: [] for k in keys}
    for c in np.atleast_1d(files):
        z = np.load(os.path.join(folder, "c%03d.npz" % c), allow_pickle=True)
        for k in keys:
            parts[k].append(z[k])
    return {k: np.concatenate(v) for k, v in parts.items()}


def load_model(args):
    return LIDPFN.load(path(args, "lidpfn_model.pkl"))


def benchmark_samples(seed, n, noise=0.0, unique=True, limit=None, noise_type="uniform"):
    """The 24 benchmark manifolds of scikit-dimension: list of (name, true dimension, points).

    noise: width of the uniform noise, or standard deviation of the Gaussian noise (noise_type "normal"), in every coordinate.
    """
    import skdim
    bm = skdim.datasets.BenchmarkManifolds(random_state=seed, noise_type=noise_type)
    data = bm.generate(name="all", n=n, noise=noise)
    truth = bm.truth["Intrinsic Dimension"].to_dict()
    out = []
    for name, x in data.items():
        x = np.asarray(x, float)
        if unique:
            x = np.unique(x, axis=0)
        out.append((name, truth[name], x))
    return out[:limit]


def lidpfn_columns(model, f3, level=0.9):
    r = model.from_statistics(f3, level)
    return {"LID-PFN": r["estimate"], "Anchor": r["anchor"], "lower": r.get("lower"), "upper": r.get("upper"),
            "log_error_size": r.get("log_error_size")}


def int_list(text):
    out = []
    for part in str(text).split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out

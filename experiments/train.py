"""Train LID-PFN: five correction models, the error-scale model and the conformal quantiles."""
import time
import numpy as np

from common import parser, path, load_chunks, SPLIT
from lidpfn.model import LIDPFN
from lidpfn.statistics import anchor_log, LOG_ESTIMATES

if __name__ == "__main__":
    args = parser(__doc__).parse_args()
    folder = path(args, "training", "")
    tr = load_chunks(folder, SPLIT["train"])
    va = load_chunks(folder, [SPLIT["val"]])
    sc = load_chunks(folder, [SPLIT["scale"]])
    cal = np.load(path(args, "training", "c%03d_three_choices.npz" % SPLIT["calib"]))
    t0 = time.time()
    model = LIDPFN.train(tr["F"], tr["Y"], va["F"], va["Y"], n_members=5)
    print("correction models: %d training manifolds, trees %s, %.0f s"
          % (len(tr["Y"]), [g.best_iteration_ for g in model.members], time.time() - t0), flush=True)
    model.fit_scale(sc["F"], sc["Y"]).calibrate(cal["F3"], cal["Y"])
    print("conformal quantiles", {a: round(q, 3) for a, q in model.quantiles.items()})
    model.save(path(args, "lidpfn_model.pkl"))

    # held-out synthetic manifolds (one choice of center points, as stored in the training set)
    te = load_chunks(folder, [SPLIT["test"]])
    f, y = te["F"], te["Y"]
    rows = {"LID-PFN": np.exp(model.log_estimate(f)), "Anchor": np.exp(anchor_log(f)),
            "Ratio statistic at k=1": np.exp(f[:, LOG_ESTIMATES[6]]), "Likelihood statistic at k=16": np.exp(f[:, LOG_ESTIMATES[2]])}
    print("held-out synthetic manifolds, relative error (%):")
    for name, est in rows.items():
        err = 100 * np.abs(est - y) / y
        print("  %-30s mean %6.2f  median %6.2f" % (name, err.mean(), np.median(err)))

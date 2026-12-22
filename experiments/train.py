"""Train LID-PFN: five correction models, the model of the error size and the conformal quantiles."""
import numpy as np

from common import parser, path, load_manifolds, DIVISION
from lidpfn.model import LIDPFN, cross_fitted_errors
from lidpfn.statistics import anchor_log, LOG_ESTIMATES

if __name__ == "__main__":
    args = parser(__doc__).parse_args()
    folder = path(args, "training", "")
    tr = load_manifolds(folder, DIVISION["train"])
    va = load_manifolds(folder, [DIVISION["stopping"]])
    cal = np.load(path(args, "training", "c%03d_three_choices.npz" % DIVISION["calibration"]))
    model = LIDPFN.train(tr["F"], tr["Y"], va["F"], va["Y"], n_members=5)
    print("training manifolds: %d, number of trees of the five models: %s"
          % (len(tr["Y"]), [g.best_iteration_ for g in model.members]), flush=True)
    errors = cross_fitted_errors(tr["F"], tr["Y"], va["F"], va["Y"])
    model.fit_error_size(tr["F"], errors).calibrate(cal["F3"], cal["Y"])
    print("conformal quantiles", {a: round(q, 3) for a, q in model.quantiles.items()})
    model.save(path(args, "lidpfn_model.pkl"))
    log_d = np.log(tr["Y"])
    print("share of the variance of log d explained by the anchor: %.3f" % (1 - np.var(log_d - anchor_log(tr["F"])) / np.var(log_d)))

    # held-out synthetic manifolds (one choice of center points, as stored in the training set)
    te = load_manifolds(folder, [DIVISION["test"]])
    f, y = te["F"], te["Y"]
    rows = {"LID-PFN": np.exp(model.log_estimate(f)), "Anchor": np.exp(anchor_log(f)),
            "Ratio statistic at k=1": np.exp(f[:, LOG_ESTIMATES[6]]), "Likelihood statistic at k=16": np.exp(f[:, LOG_ESTIMATES[2]])}
    print("held-out synthetic manifolds, relative error (%):")
    for name, est in rows.items():
        err = 100 * np.abs(est - y) / y
        print("  %-30s mean %6.2f  median %6.2f" % (name, err.mean(), np.median(err)))

"""LID-PFN: anchor, correction model, error-size model and conformal intervals."""
import pickle
import warnings
import numpy as np

from .statistics import (ANCHOR, LOG_ESTIMATES, SPREADS, LOG_N, MEDIAN_16, IQR_16, SUBSAMPLE, LOGLOG,
                         anchor_log, distance_statistics)
from .prior import sample_manifold

ALPHAS = (0.05, 0.1, 0.2, 0.32)
CENTER_SEEDS = (0, 1, 2)


def model_inputs(stats, variant="full"):
    """Inputs of the correction model. Log estimates are expressed relative to the anchor.

    variant:
      "full"                             all 41 statistics (42 inputs with the anchor)
      "multiscale_only"                  the multi-scale likelihood and ratio estimates, their spreads and log N
      "without_loglog"                   all but the log-log ratios (used for the comparison of priors)
      "without_loglog_and_subsample"     all but the log-log ratios and the sub-sample estimates
      "without_subsample_and_quantiles"  all but the sub-sample estimates and the quantiles of the local estimate
    """
    f = np.atleast_2d(stats)
    c = anchor_log(f)
    parts = [c[:, None], f[:, [LOG_N]], f[:, LOG_ESTIMATES] - c[:, None], f[:, SPREADS]]
    if variant in ("full", "without_loglog", "without_loglog_and_subsample"):
        parts += [f[:, [MEDIAN_16]] - c[:, None], f[:, [IQR_16]]]
    if variant in ("full", "without_loglog"):
        parts += [f[:, SUBSAMPLE] - c[:, None]]
    if variant in ("full", "without_subsample_and_quantiles"):
        parts += [f[:, LOGLOG] - c[:, None]]
    return np.hstack(parts), c


def fit_member(f_train, y_train, f_val, y_val, variant="full", objective="l1", seed=0, inputs=None):
    """One boosted decision-tree model of the correction log d - c, with early stopping on validation data."""
    import lightgbm as lgb
    inputs = inputs or (lambda f: model_inputs(f, variant))
    x, c = inputs(f_train)
    xv, cv = inputs(f_val)
    g = lgb.LGBMRegressor(objective=objective, n_estimators=5000, learning_rate=0.03, num_leaves=31, min_child_samples=20,
                          subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, n_jobs=1, verbose=-1,
                          random_state=seed)
    with warnings.catch_warnings():               # LightGBM 4.7 warns about the name of the argument eval_set
        warnings.simplefilter("ignore")
        g.fit(x, np.log(y_train) - c, eval_set=[(xv, np.log(y_val) - cv)],
              eval_metric="l1" if objective == "l1" else "l2", callbacks=[lgb.early_stopping(200, verbose=False)])
    return g


def cross_fitted_errors(f, y, f_val, y_val, folds=5, seed=0, variant="full"):
    """Errors log d - log estimate of the training manifolds, each from a model trained without that manifold."""
    fold = np.random.default_rng(seed).permutation(len(y)) % folds
    err = np.zeros(len(y))
    for k in range(folds):
        out = fold == k
        g = fit_member(f[~out], y[~out], f_val, y_val, variant=variant, seed=k)
        x, c = model_inputs(f[out], variant)
        err[out] = np.log(y[out]) - c - g.predict(x)
    return err


def three_choice_statistics(x, seeds=CENTER_SEEDS, n_centers=1000):
    return np.array([distance_statistics(x, n_centers=n_centers, seed=s) for s in seeds])


class LIDPFN:
    def __init__(self, members, error_model=None, quantiles=None, variant="full"):
        self.members, self.error_model, self.quantiles, self.variant = members, error_model, quantiles, variant

    # ------------------------------------------------------------------ training
    @classmethod
    def train(cls, f_train, y_train, f_val, y_val, n_members=5, variant="full"):
        members = [fit_member(f_train, y_train, f_val, y_val, variant=variant, seed=s) for s in range(n_members)]
        return cls(members, variant=variant)

    def fit_error_size(self, f, errors):
        """Boosted model of the log absolute log error, which sets the width of the intervals."""
        import lightgbm as lgb
        x, _ = model_inputs(f, self.variant)
        a = np.abs(errors)
        self.error_model = lgb.LGBMRegressor(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=40,
                                             subsample=0.8, subsample_freq=1, colsample_bytree=0.8, n_jobs=1, verbose=-1,
                                             random_state=0).fit(x, np.log(a + 1e-3))
        return self

    def calibrate(self, f3, y):
        """Split conformal quantiles from data sets given by their statistics at three choices of center points."""
        m = np.array([self.log_estimate(f).mean() for f in f3])
        s = np.array([self.error_size(f).mean() for f in f3])
        scores = np.abs(np.log(y) - m) / s
        n = len(scores)
        self.quantiles = {a: float(np.quantile(scores, min(1.0, np.ceil((n + 1) * (1 - a)) / n))) for a in ALPHAS}
        return self

    # ------------------------------------------------------------------ prediction
    def log_estimate(self, stats):
        x, c = model_inputs(stats, self.variant)
        return c + np.mean([g.predict(x) for g in self.members], axis=0)

    def error_size(self, stats):
        x, _ = model_inputs(stats, self.variant)
        return np.exp(self.error_model.predict(x))

    def from_statistics(self, f3, level=0.9):
        """Estimate and interval from the statistics of one data set at several choices of center points."""
        f3 = np.atleast_2d(f3)
        m = self.log_estimate(f3).mean()
        out = dict(estimate=float(np.exp(m)), anchor=float(np.exp(anchor_log(f3).mean())))
        out["integer"] = max(1, int(np.floor(out["estimate"] + 0.5)))
        if self.error_model is not None and self.quantiles is not None:
            s = self.error_size(f3).mean()
            q = self.quantiles[round(1 - level, 2)]
            out.update(lower=float(np.exp(m - q * s)), upper=float(np.exp(m + q * s)), log_error_size=float(np.log(s)))
        return out

    def estimate(self, x, level=0.9, max_points=6000, n_subsets=5, subset_size=5000, seed=0):
        """Estimate the intrinsic dimension of the point cloud x (N x D).

        Repeated points are removed first. Data sets larger than max_points receive the median over random subsets
        of subset_size points.
        """
        x = np.unique(np.asarray(x, dtype=np.float64), axis=0)
        if len(x) <= max_points:
            return self.from_statistics(three_choice_statistics(x), level)
        rng = np.random.default_rng(seed)
        parts = [self.from_statistics(three_choice_statistics(x[rng.choice(len(x), subset_size, replace=False)]), level)
                 for _ in range(n_subsets)]
        out = {k: float(np.median([p[k] for p in parts])) for k in parts[0] if k != "integer"}
        out["integer"] = max(1, int(np.floor(out["estimate"] + 0.5)))
        return out

    # ------------------------------------------------------------------ storage
    def save(self, path):
        with open(path, "wb") as fh:
            pickle.dump(dict(members=self.members, error_model=self.error_model, quantiles=self.quantiles,
                             variant=self.variant), fh)

    @classmethod
    def load(cls, path):
        with open(path, "rb") as fh:
            s = pickle.load(fh)
        return cls(s["members"], s["error_model"], s["quantiles"], s["variant"])


def statistics_at_three_choices(seed, size, **prior_kwargs):
    """Draw the manifolds of one file again and return their statistics at three choices of center points."""
    rng = np.random.default_rng(seed)
    f3, y = [], []
    for _ in range(size):
        x, d, _ = sample_manifold(rng, **prior_kwargs)
        rng.integers(1 << 30)                      # random number that fixes the center points of the stored statistics
        f3.append(three_choice_statistics(x))
        y.append(d)
    return np.array(f3), np.array(y)

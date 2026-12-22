"""Error measures and bootstrap intervals over whole manifolds or base images."""
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


def relative_error(est, true):
    est, true = np.asarray(est, float), np.asarray(true, float)
    return np.abs(est - true) / true


def summary(estimates, truth, clusters=None, n_boot=4000, ref="LID-PFN", seed=0):
    """Errors, ranks, shares of correct integers, bias and bootstrap intervals of every estimator, and its comparison with ref.

    estimates: DataFrame (rows: data sets, columns: estimators); truth: array of true dimensions;
    clusters: resampling unit of each row (a manifold or a base image). An estimator without an estimate
    on a data set is left out of the ranks on that data set.
    """
    err = estimates.apply(lambda c: relative_error(c.values, truth))
    ranks = err.rank(axis=1, method="average")
    out = pd.DataFrame({"mean_rel_err_%": 100 * err.mean(), "median_rel_err_%": 100 * err.median(), "mean_rank": ranks.mean()})
    integer = np.maximum(1, np.floor(estimates + 0.5))
    out["integer_correct_%"] = [100 * float((integer[c].values == np.asarray(truth)).mean()) for c in estimates]
    out["mean_log2_ratio"] = [float(np.nanmean(np.log2(np.maximum(estimates[c].values, 1e-9) / np.asarray(truth, float)))) for c in estimates]
    rng = np.random.default_rng(seed)
    cl = np.arange(len(err)) if clusters is None else np.asarray(clusters)
    units = np.unique(cl)
    rows = {u: np.where(cl == u)[0] for u in units}
    boots = []
    for _ in range(n_boot):
        pick = np.concatenate([rows[u] for u in rng.choice(units, len(units), replace=True)])
        boots.append(err.iloc[pick].mean())
    b = pd.DataFrame(boots)
    out["ci_low_%"] = 100 * b.quantile(0.025)
    out["ci_high_%"] = 100 * b.quantile(0.975)
    if ref in err:
        ratio = b[ref].values[:, None] / b.values
        out["error_ratio"] = err[ref].mean() / err.mean()
        out["ratio_low"] = np.quantile(ratio, 0.025, axis=0)
        out["ratio_high"] = np.quantile(ratio, 0.975, axis=0)
        out["ref_closer_%"] = [100 * float((err[ref] < err[c]).mean()) for c in err]
        per = err.groupby(cl).mean()
        out["units_ref_lower"] = [int((per[ref] < per[c]).sum()) for c in err]
        out["wilcoxon_p"] = [np.nan if c == ref else float(wilcoxon(per[ref], per[c]).pvalue) for c in err]
    return out.sort_values("mean_rel_err_%")


def paired_interval(diff, units, n_boot=4000, seed=0):
    """95% bootstrap interval of the mean difference, over units (manifolds)."""
    per = pd.Series(np.asarray(diff, float)).groupby(np.asarray(units)).mean().values
    rng = np.random.default_rng(seed)
    boot = per[rng.integers(0, len(per), (n_boot, len(per)))].mean(axis=1)
    return np.quantile(boot, 0.025), np.quantile(boot, 0.975)

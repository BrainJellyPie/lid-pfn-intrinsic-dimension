"""Nine simulated physical and neural systems with a known number of state variables, without and with weak sensor noise."""
import numpy as np
import pandas as pd

from common import parser, path, save, load_model, lidpfn_columns
from unseen_families import estimates
from lidpfn.classical_estimators import danco_reused
from lidpfn.model import three_choice_statistics
from lidpfn.metrics import relative_error
from lidpfn.systems import SYSTEMS, add_sensor_noise

SAMPLES, NOISE = (401, 402, 403, 404), (0.0, 0.01)
NAMES = ["LID-PFN", "TwoNN", "MiND-ML", "GRIDE", "MLE", "L2N2", "TLE", "DANCo", "GeoMLE", "FCI"]

if __name__ == "__main__":
    args = parser(__doc__).parse_args()
    model = load_model(args)
    n, rows = 400 if args.quick else 2500, []
    for s in SAMPLES[:1] if args.quick else SAMPLES:
        for j, (name, (gen, dims)) in enumerate(SYSTEMS.items()):
            for d in dims[:2] if args.quick else dims:
                rng = np.random.default_rng([s, j, d])
                clean = gen(n, d, rng)
                for noise in NOISE:
                    x = np.unique(clean if noise == 0 else add_sensor_noise(clean, noise, rng), axis=0)
                    f3 = three_choice_statistics(x)
                    rows.append(dict(system=name, d=d, sample=s, noise=noise, D=x.shape[1], F3=f3, DANCo=danco_reused(x),
                                     **estimates(x), **lidpfn_columns(model, f3)))
            print(s, name, flush=True)
    save(rows, path(args, "results", "simulated_systems.pkl"))
    t = pd.DataFrame(rows)
    t["covered"], t["width"] = (t.lower <= t.d) & (t.d <= t.upper), t.upper / t.lower
    err = t[["system", "d", "noise"]].copy()
    for e in NAMES:
        err[e] = 100 * relative_error(t[e], t.d)
        t[e + " integer"] = t[e].clip(lower=1).round() == t.d
    table = err.groupby(["noise", "system"], sort=False)[NAMES].mean()
    table[["coverage", "median width"]] = t.groupby(["noise", "system"], sort=False).agg(c=("covered", "mean"), w=("width", "median"))
    table.round(3).to_csv(path(args, "results", "simulated_systems.csv"))
    print(table.round(2).to_string())
    t[t.noise == 0].groupby(["system", "d"], sort=False)[NAMES + ["lower", "upper"]].mean().round(3).to_csv(
        path(args, "results", "simulated_systems_estimates.csv"))
    print("share of correct nearest integers (%)")
    print((100 * t.groupby("noise")[[e + " integer" for e in NAMES] + ["covered"]].mean()).round(1).T.to_string())

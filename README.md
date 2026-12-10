# LID-PFN

LID-PFN estimates the intrinsic dimension of a point cloud. It computes 41 statistics of nearest-neighbor distances, takes a robust classical estimate (the anchor) from them, and adds a correction learned by boosted decision trees from synthetic manifolds of known dimension. A second tree model and split conformal calibration give an interval for each estimate.

This repository contains the code that generates the synthetic training manifolds, trains the estimator and runs every experiment of the paper. It contains no data and no results; all of them are produced by the scripts below.

## Installation

Python 3.12 or later.

```bash
pip install -r requirements.txt
```

The versions in `requirements.txt` are those used for the paper. Other versions run the code, but nearest-neighbor ties, tree training and the classical estimators can then give slightly different numbers.

## Estimating the intrinsic dimension of your data

A trained model is needed first (steps 1 and 2 below). Then:

```python
import numpy as np
from lidpfn import LIDPFN

model = LIDPFN.load("work/lidpfn_model.pkl")
x = np.load("my_points.npy")            # N x D array
result = model.estimate(x, level=0.9)
print(result["estimate"], result["lower"], result["upper"])
```

`estimate` averages the log estimate over three random choices of up to 1,000 center points. For more than 6,000 points it returns the median over five random subsets of 5,000 points. `level` is one of 0.68, 0.8, 0.9 and 0.95.

## Reproducing the experiments

All scripts write to `work/` (change with `--work`). Run them from the repository root in this order:

| Step | Command | Produces |
|---|---|---|
| 1 | `python experiments/make_training_set.py` | 44 chunks of 1,000 synthetic manifolds and their statistics |
| 1b | `python experiments/make_training_set.py --prior fixed_scale` | 17 chunks of the prior with a fixed GP length scale, used only in step 9 |
| 2 | `python experiments/train.py` | `work/lidpfn_model.pkl`; held-out synthetic manifolds (Supplementary Table 16) |
| 3 | `python experiments/benchmark.py --tuned` | benchmark manifolds and computation times (Figs. 2 and 5(d), Supplementary Tables 2 to 5) |
| 4 | `python experiments/sample_size_and_noise.py` | sample size, noise and replicate samples (Fig. 4, Supplementary Tables 10 to 14) |
| 5 | `python experiments/real_images.py --set balanced --data DATA` and `--set original_range` | real-image manifolds (Fig. 3, Supplementary Tables 6 to 9) |
| 6 | `python experiments/unseen_families.py` | families absent from training (Supplementary Table 18) |
| 7 | `python experiments/large_data.py` | 10,000 and 20,000 points (Supplementary Table 19) |
| 8 | `python experiments/further_checks.py` | flat cubes and variation over center points (Supplementary Tables 1 and 28) |
| 9 | `python experiments/components.py` | models with one component removed or changed (Figs. 4, 5(b) and 5(c), Supplementary Tables 15, 17, 20 and 21) |
| 10 | `python experiments/intervals.py` | coverage, width and recalibration of the intervals (Fig. 5(a), Supplementary Tables 22 to 24) |

Steps 9 and 10 use the results of steps 3 to 5. Each script prints its tables and saves them as CSV files in `work/results/`.

To check the installation first, add `--quick` to every command. This runs each step on a few manifolds in minutes; its numbers differ from those of the paper.

### Data for the real-image manifolds

Step 5 renders image manifolds from scikit-image sample photographs, COIL-100 objects and MNIST test digits. Place the last two in one folder and pass it as `--data`:

```
DATA/
  coil-100/obj10__0.png, obj12__0.png, obj13__0.png, obj14__0.png, obj16__0.png, obj17__0.png
  t10k-images-idx3-ubyte.gz
```

COIL-100 is distributed by the Columbia Object Image Library (https://www.cs.columbia.edu/CAVE/software/softlib/coil-100.php); only view 0 of the six objects is used. `t10k-images-idx3-ubyte.gz` is the MNIST test image file; the test images with index 0, 1 and 2 are used.

## Reproducibility

Every random draw has a fixed seed: chunk `c` of the training set is drawn with seed 60000 + `c` (50000 + `c` for the prior with a fixed GP length scale), the benchmark samples with the seeds given in each script, and each tree model with its own seed. The one exception is the KNN estimator of scikit-dimension, which in its standard settings draws random subsets without a seed, so its estimates vary between runs.

## Repository layout

```
lidpfn/          the estimator and the experiment components
  prior.py       synthetic manifold prior
  statistics.py  the 41 distance statistics and the anchor
  model.py       correction model, scale model, conformal intervals
  baselines.py   classical estimators (scikit-dimension, L2N2, FCI)
  images.py      image manifolds with a known number of free parameters
  families.py    manifold families absent from the prior
  metrics.py     relative error, ranks and bootstrap intervals
experiments/     one script for each group of experiments
```

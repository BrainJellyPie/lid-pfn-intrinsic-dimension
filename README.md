# LID-PFN

LID-PFN estimates the intrinsic dimension of a data set. The method computes 41 statistics of the distances between neighboring points, takes a classical estimate (the anchor) from them and adds a correction. The correction is learned by boosted decision trees from synthetic manifolds of known dimension. A second model and split conformal calibration give an uncertainty interval for each estimate.

The repository contains the estimator, the generator of the synthetic manifolds and the code of the analyses in the article "Accurate estimation of intrinsic dimension with a correction learned from synthetic manifolds". Data and results are not included. They can be computed with the scripts described below.

## Installation

Python 3.12 or later is required.

```bash
pip install -r requirements.txt
```

The file `requirements.txt` lists the versions used for the article. With other versions, the numbers can differ slightly, because the libraries treat equal distances, the training of the trees and some classical estimators differently.

## Estimating the intrinsic dimension of a data set

The model is trained with steps 1 and 3 of the table below. It can then be applied to any data set:

```python
import numpy as np
from lidpfn import LIDPFN

model = LIDPFN.load("work/lidpfn_model.pkl")
x = np.load("my_points.npy")            # one row per point, one column per measured variable
result = model.estimate(x, level=0.9)
print(result["estimate"], result["lower"], result["upper"])
```

`estimate` removes repeated points and averages the logarithm of the estimate over three random choices of up to 1,000 center points. For more than 6,000 points, it returns the median over five random subsets of 5,000 points. The level of the interval, `level`, is 0.68, 0.8, 0.9 or 0.95.

## Analyses in the article

Each script in `experiments/` belongs to one group of analyses and is started from the main folder of the repository. Results are written to the folder `work/`, or to another folder given with `--work`.

| Step | Command | Content |
|---|---|---|
| 1 | `python experiments/make_training_set.py` | 44 files with 1,000 synthetic manifolds each (their distance statistics): 40 for training and one each for early stopping, for the comparison of model variants, for calibration and for testing |
| 2 | `python experiments/make_training_set.py --prior fixed_scale` | 17 files of the alternative prior, used in step 17 |
| 3 | `python experiments/train.py` | `work/lidpfn_model.pkl`; error on held-out synthetic manifolds |
| 4 | `python experiments/benchmark.py --tuned` | benchmark manifolds, tuned classical estimators and computation times |
| 5 | `python experiments/sample_size_and_noise.py` | five samples of the benchmark at each sample size and noise level |
| 6 | `python experiments/real_images.py --set balanced --data DATA`, also with `--set original_range` and `--set further_bases` | manifolds rendered from real images |
| 7 | `python experiments/simulated_systems.py` | nine simulated physical and neural systems |
| 8 | `python experiments/system_variants.py` | conserved quantities, equal time steps, spike counts and smaller numbers of states |
| 9 | `python experiments/trajectories.py` | states along single trajectories, recorded at random or equal times |
| 10 | `python experiments/system_conditions.py` | condition numbers, frame interval of the pendulum video, 10,000 states |
| 11 | `python experiments/unseen_families.py` | families and densities absent from the prior, two chaotic attractors |
| 12 | `python experiments/fractal_sets.py` | products of Cantor sets with non-integer dimension |
| 13 | `python experiments/recorded_data.py` | outliers, unequal noise and rounded values; error against dimension and sample size |
| 14 | `python experiments/large_data.py` | 10,000 and 20,000 points, with intervals |
| 15 | `python experiments/further_checks.py` | flat cubes, dimensions above the prior and variation over the choice of center points |
| 16 | `python experiments/statistics_by_scale.py` | ratio estimate at every neighborhood size for five types of manifolds |
| 17 | `python experiments/components.py` | models with one part removed or changed, size of the training set, other regression models |
| 18 | `python experiments/intervals.py` | coverage and width of the intervals, other constructions, detection of large errors, recalibration |
| 19 | `python experiments/stronger_noise.py` | prior extended to stronger noise |
| 20 | `python experiments/further_shapes.py` | prior extended to further shapes and densities, grid of departures, one unseen family left out |
| 21 | `python experiments/prior_composition.py` | models without strong stretching, with lower weights of the strongly stretched manifolds or with another distribution of the dimension |
| 22 | `python experiments/further_comparisons.py --data DATA` | GeoMLE on further test sets, median of the classical estimates, likelihood interval of TwoNN |
| 23 | `python experiments/further_estimators.py --data DATA` | curvature-adjusted PCA, expected simplex skewness, corrected FSA and DANCo with the precomputed calibration on all test sets |
| 24 | `python experiments/digits.py --data DATA` | digit classes of MNIST at four sample sizes and joined data sets |
| 25 | `python experiments/rounded_estimates.py` | estimates rounded to the nearest integer on all test sets |

Steps 17 to 22 and step 25 use the results of earlier steps. The tables are printed and stored as CSV files in `work/results/`. Computation times depend on the computer.

With the option `--quick`, a script uses a few small data sets, which is useful for checking the installation. The numbers then differ from the article.

### Images

The image manifolds (steps 6, 22 and 23) are rendered from sample photographs of scikit-image, objects of COIL-100 and digits of MNIST. Step 24 uses the digit classes of the MNIST training images. The files are expected in one folder, given with `--data`:

```
DATA/
  coil-100/obj<object>__0.png
  t10k-images-idx3-ubyte.gz
  train-images-idx3-ubyte.gz
  train-labels-idx1-ubyte.gz
```

COIL-100 is distributed by the Columbia Object Image Library (https://www.cs.columbia.edu/CAVE/software/softlib/coil-100.php). Only the first view of the objects listed in `experiments/real_images.py` is needed. The other files are the standard MNIST files.

## Random numbers

All random draws are reproducible. File `c` of the synthetic manifolds is drawn with seed 60000 + `c`, where `c` runs from 0 to 29 and from 46 to 59 (the numbers in between are not used), and the files of the alternative prior with seed 50000 + `c`. The seeds of the test data are given in each script. The only exception is the KNN estimator of scikit-dimension, which draws random subsets without a seed in its standard form.

## Files

```
lidpfn/
  prior.py                 synthetic prior
  statistics.py            the 41 distance statistics and the anchor
  model.py                 correction model, model of the error size, conformal intervals
  classical_estimators.py  estimators of scikit-dimension, L2N2, FCI, GeoMLE, ESS, corrected FSA
                           and curvature-adjusted PCA
  images.py                image manifolds with a known number of free parameters
  systems.py               simulated physical, molecular and neural systems
  families.py              manifold families absent from the prior
  extended_prior.py        further shapes and densities for the prior
  metrics.py               relative error, ranks and bootstrap intervals
experiments/               one script for each group of analyses
```

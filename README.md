# SCARF-BCI · Three-command EEG decoding

Can a decoder recognize the same three mental commands in a person who has supplied no labelled examples? This repository contains research code for classifying four-second scalp electroencephalography (EEG) windows during imagined movement of the non-dominant hand, mental subtraction and letter-cued word generation. The learning problem is to identify the instructed task. A subtraction prediction, for example, gives no information about the numbers being subtracted.

## Run a first example

You need GitHub access to this repository and Python 3.12. From a terminal on macOS or Linux:

```sh
git clone https://github.com/Jeff-2000/eeg-bci-research.git
cd eeg-bci-research
python3.12 -m venv .venv
.venv/bin/python -m pip install -e '.[neural]'
```

The neural extra installs PyTorch. For classical models alone, use `-e .` in the last command. The [environment snapshot](requirements.lock) records the research environment.

This example takes two generated windows through the spectral feature extractor. It works on CPU with the classical installation and requires no downloads after setup.

```sh
.venv/bin/python - <<'PY'
import numpy as np
from eeg_bci.classical import spectral_features

windows = np.random.default_rng(33).normal(size=(2, 41, 480))
features = spectral_features(windows)
print(features.shape, bool(np.isfinite(features).all()))
PY
```

Expected output: `(2, 164) True`. Each window yields four log band powers per electrode. The example checks the data path using generated signals. To run the repository's synthetic test suite:

```sh
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 \
  .venv/bin/python -m unittest discover -s tests -v
```

## Run a classical model on your own prepared data

The [classical runner](scripts/run_classical.py) fits a spectral or log-covariance classifier and evaluates it on the split you supply. Read the [preparation, split and resource requirements](REPRODUCING.md) first. You need an NPZ containing finite microvolt windows of shape `(N, 41, 480)` sampled at 120 Hz, integer labels (imagery 0, subtraction 1, word generation 2), unique window IDs, a metadata manifest and a split that binds IDs to those exact files. Verify the electrode order and reference against the acquisition metadata. Keep every run and session of a held-out participant outside fitting and selection when testing transfer to a new person.

Inspect the CLI with `.venv/bin/python scripts/run_classical.py --help`. Once you have prepared the files, use the training command in [REPRODUCING.md](REPRODUCING.md) with your paths and a fresh output directory. A completed run writes `run.json`, `predictions.csv` and a `model/` directory. Check the run status before interpreting predictions. Reproducing the full fusion study also requires its data partitions, neural training and calibration workflow, and fitted parameters. This code snapshot distributes neither EEG recordings nor trained weights.

## How the selected decoder works

The neural branch centers each channel in the current window, divides by its root-mean-square amplitude (floor `1e-6`), and applies a compact temporal and spatial convolutional network. The covariance branch filters the centered window at 4–40 Hz, estimates a shrinkage covariance matrix, and takes its matrix logarithm. Its 861 distinct symmetric coordinates enter a standardized L2 multinomial logistic regression. Scaling is learned from training examples.

The final refit used covariance regularization `C=0.1`. For each branch probability vector `p`, temperature scaling gives `q = softmax(log(clip(p, 1e-12, 1)) / 2)`. The decoder selects the largest entry of `0.75 * q_neural + 0.25 * q_covariance`. The weights and temperatures were selected using participant-disjoint predictions from training data. This decoder uses a fixed reference and no external pretraining.

## What the evaluation showed

Each of ten PROTEUS participants was held out in turn. All five models below were evaluated on the same 2,655 windows. Balanced accuracy was calculated within each participant–session–interface combination and averaged equally across the 28 combinations. Thus participants with more combinations contributed more to the overall score. [PROTEUS data and citation](https://doi.org/10.82901/nemar.nm000290)

| Decoder | Mean cell balanced accuracy |
| --- | ---: |
| Calibrated neural and log-covariance fusion | **47.07%** |
| Exploratory FBCNet-inspired network | 46.27% |
| Spectral linear classifier | 44.07% |
| Log-covariance linear classifier | 42.30% |
| Compact convolutional network | 42.16% |

Fusion exceeded the filter-bank network by 0.80 percentage points overall, while scoring lower for six of the ten people. These results come from one previously studied cohort and one neural training seed. They give limited evidence about how the decoders would rank in a new population.

A later experiment compared broadband and four-band covariances **within a different fusion model** that updated its reference using earlier windows from the same session. Four bands improved balanced accuracy by 4.01 points in six development participants. In the other four, whose results under earlier models had been inspected, the score rose from 44.72% to 45.59%. The gain of 0.88 points, calculated before rounding, missed the prespecified two-point minimum. Subtraction recall rose by 3.14 points and imagery recall fell by 2.56 points. We retained the static decoder. The four-band runs used different training sets from the ten-person comparison above. Their full pipeline is outside this snapshot.

## Repository guide

| Location | What it contains |
| --- | --- |
| [src/eeg_bci/](src/eeg_bci/) | Classical and compact neural models, feature transforms, adaptation, grouped splitting, streaming evaluation and scoring |
| [scripts/](scripts/) | Classical training and evaluation entry point and resource guard |
| [tests/](tests/) | Synthetic checks of input contracts, covariance geometry, partitions and resource safeguards |
| [REPRODUCING.md](REPRODUCING.md) | Data contract, worked CLI invocation, resource limits and additional inputs required for empirical reproduction |
| [Public source identifiers](public-sources.json) and [third-party notices](THIRD_PARTY_NOTICES.md) | Upstream provenance and dependency terms |

Original project code is distributed under the [MIT license](LICENSE). Check the source dataset's access, attribution and secondary-use terms before working with recordings.

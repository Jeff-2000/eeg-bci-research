# EEG mental-command decoding research code

Exploratory implementations for three instructed EEG tasks: kinesthetic motor imagery (0), mental subtraction (1), and word generation (2). Input windows are microvolts with shape (batch, 41, 480), sampled at 120 Hz. Shape checking cannot verify acquisition, units or channel order.

This is a **code-only snapshot**. It contains no manuscript, private notes, EEG, participant predictions, trained weights or competition archives. It is not a ready-to-submit decoder or a complete reproduction of an empirical study.

## Included implementations

- Spectral linear and standardized log-covariance classifiers.
- Compact EEGNet-inspired and FBCNet-inspired project models, rather than exact published or organizer reproductions.
- A conservative past-window log-covariance shift experiment; it is not affine-invariant covariance alignment.
- Static whitened-tangent and spectral-concatenation feature utilities.
- Explicit partition, provenance, metric and session-replay utilities.

The metric is equal participant/session/interface cell mean of balanced accuracy, using true/predicted class-union semantics. Predicted-only classes contribute zero recall. This implementation rejects empty input. Official deployed behavior must be checked against the applicable pinned organizer code; this snapshot does not bundle that code or its parity tests.

## Selected decoder recipe

The local release used a frozen, two-branch decoder. The compact EEGNet-inspired
branch normalizes each channel within the current window by centering and dividing
by its RMS (floor `1e-6`). The classical branch centers the window, filters it at
4–40 Hz, computes an OAS shrinkage covariance, and applies a matrix logarithm.
Its 861 symmetric coordinates feed a standardized L2 multinomial logistic
regression (`C=0.1`), with feature scaling learned from training data.

For a branch's three-class probability vector `p`, temperature scaling is
`q(p) = softmax(log(clip(p, 1e-12, 1)) / 2)`. The prediction is
`argmax(0.75 * q(p_neural) + 0.25 * q(p_covariance))`. The deployed recipe
has no running session updates. Selection used participant-disjoint source
predictions, followed by refitting both branches on the permitted public
PROTEUS release ([dataset DOI](https://doi.org/10.82901/nemar.nm000290)).
No external EEG corpus or pretrained weights were used for this decoder.

## Public evaluation results

| Model | Equal-cell balanced accuracy |
| --- | ---: |
| Neural + log-covariance fusion | **47.07%** |
| FBCNet-inspired comparator | 46.27% |
| Spectral classifier | 44.07% |
| Log-covariance classifier | 42.30% |
| Compact neural classifier | 42.16% |

All five scores use the same ten-participant public PROTEUS evaluation. Each
fold holds out one participant and uses the other participants for fitting
and model selection. The score averages balanced accuracy equally across
participant × session × interface cells.

Fusion led the strongest comparator by **0.80 percentage points** overall,
while scoring lower for six of the ten participants. These exploratory results
come from one public cohort with prior development exposure and one neural
training seed. The final refitted archive had a separate public replay for
interface and packaging checks. Its sealed competition score remains unknown.

## Installation

Use Python 3.12 or newer in an isolated environment. Core package:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -e .
```

For neural modules, install the optional extra with `.venv/bin/python -m pip install -e '.[neural]'`. Choose hardware-compatible PyTorch distributions deliberately. The supplied `requirements.lock` is a historical full-environment version snapshot, not a hash-locked, minimal, cross-platform or CUDA-certified environment. Installing the package alone does not reproduce that environment.

## Synthetic checks

```sh
PYTHONPATH=src OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 \
  .venv/bin/python -m unittest discover -s tests -v
```

These tests exercise synthetic arrays, mathematical identities, partition integrity and mocked resource failures. They do not train classifiers, run real EEG inference or establish scientific efficacy. Read [reproduction guidance](REPRODUCING.md) before executing training commands.

## Scientific limits

Predictive decoding of three instructed tasks is not unrestricted thought reading or clinical validation. Model selection and all learned transforms must use training/source partitions; preserve participant/run/trial grouping and chronological session isolation. Repeated development comparisons can bias conclusions even with participant-disjoint fits. Seeds and windows are not independent participants. Do not claim novelty, superiority, physiological mechanism, journal readiness or competition acceptance from these code tests.

No independent human scientific approval or institutional ethics determination is asserted. Dataset permissions, secondary-use requirements and attribution must be checked for any data actually used. This snapshot carries no efficacy certification or sealed-test ranking.

[Third-party provenance and dependencies](THIRD_PARTY_NOTICES.md) · [Public-source identifiers](public-sources.json)

Original project code is provided under the [MIT licence](LICENSE). External projects/data retain their own terms. Git ignore rules are not encryption; use an explicit inclusion review before future commits.

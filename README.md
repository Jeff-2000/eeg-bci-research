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

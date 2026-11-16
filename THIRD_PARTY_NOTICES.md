# Third-party provenance and redistribution boundaries

The MIT licence in this snapshot applies to the original project files only. NumPy, SciPy, scikit-learn, PyTorch and the other packages named in requirements.lock are external dependencies; no dependency distributions are bundled. Their respective licence terms remain applicable.

The code describes algorithms and project implementations inspired by EEGNet, FBCNet, covariance methods and classical shrinkage/logistic regression. Such attribution is not an assertion of exact reproduction, author endorsement or patent clearance. See the original model articles and upstream project documentation before making scientific comparisons.

- EEGNet: Lawhern et al. (2018), Journal of Neural Engineering, DOI 10.1088/1741-2552/aace8c.
- Braindecode: https://github.com/braindecode/braindecode
- scikit-learn OAS implementation: https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/covariance/_shrunk_covariance.py
- Neural Interfaces competition: https://github.com/neural-interfaces26/2026-competition
- NeuroAI: https://github.com/facebookresearch/neuroai

No organizer or NeuroAI source, article text or data is included. A recorded local upstream audit found no explicit competition repository licence at its pinned version; this is why its source is excluded. That historical finding is not a legal opinion or proof about later upstream changes. NeuroAI's recorded licence was MIT, but its source is also excluded in this initial snapshot. Public visibility is not permission to redistribute.

The source audit checks comments, declared inspirations and file origins; it is not a forensic guarantee that every implementation has no similarity to outside code. Identified copied material requiring unfulfilled notices must be excluded before commit. Contributors should report any overlooked provenance obligation before publication.

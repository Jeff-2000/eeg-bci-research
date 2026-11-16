"""Isolated static geometry preparation. No classifier or experiment runner.

Training references/scalers are constructed only from explicitly bound training
rows. This module is not imported by any frozen release or existing runner.
"""
from dataclasses import asdict, dataclass
import hashlib
import json
import numpy as np
from scipy.signal import butter, sosfiltfilt
from .classical import _oas_covariance, _windows, _vectorize
from .splits import validate_partition

ARMS = ('logeuclidean', 'whitened_tangent')
C_GRID = (0.1, 1.0, 10.0)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class GeometryPartition:
    train: tuple
    valid: tuple
    excluded: tuple = ()

    def __post_init__(self):
        for key in ('train', 'valid', 'excluded'):
            object.__setattr__(self, key, tuple(getattr(self, key)))
        if not self.train or not self.valid:
            raise ValueError('Nonempty training and validation partitions required')
        validate_partition({'train': self.train, 'valid': self.valid,
                            'excluded': self.excluded}, subject_disjoint=True)

    @property
    def train_ids(self): return tuple(r.uid for r in self.train)

    @property
    def sha256(self):
        return digest({k: [asdict(r) for r in getattr(self, k)]
                       for k in ('train', 'valid', 'excluded')})


def covariances(X):
    """Same fixed window filtering/OAS as classical.covariance_logs; no fit."""
    X = _windows(X)
    sos = butter(4, [4., 40.], fs=120., btype='bandpass', output='sos')
    filtered = sosfiltfilt(sos, X-X.mean(axis=-1, keepdims=True), axis=-1)
    out = []
    for x in filtered:
        c = _oas_covariance(x.T)
        c = (c+c.T)/2
        if np.trace(c) <= 0: raise ValueError('Zero covariance window')
        w, v = np.linalg.eigh(c)
        floor = max(1e-12*np.trace(c)/41, 1e-12)
        # Preserve original matrix unless a numerical eigenvalue floor is needed.
        if np.any(w < floor): c = (v*np.maximum(w, floor))@v.T
        out.append(c)
    return validate_covariances(np.stack(out))


def validate_covariances(C):
    C = np.asarray(C, dtype=np.float64)
    if C.ndim != 3 or C.shape[1:] != (41, 41) or len(C) == 0:
        raise ValueError('Expected nonempty (N,41,41) covariance matrices')
    if not np.isfinite(C).all() or not np.allclose(C, C.transpose(0,2,1), atol=1e-12, rtol=1e-10):
        raise ValueError('Nonfinite or asymmetric covariance')
    C = (C+C.transpose(0,2,1))/2
    if np.any(np.linalg.eigvalsh(C) <= 0): raise ValueError('Covariance must be SPD')
    return C


def matrix_log(C):
    C = validate_covariances(C)
    w, v = np.linalg.eigh(C)
    floor = np.maximum(1e-12*np.trace(C, axis1=1, axis2=2)/41, 1e-12)
    return (v*np.log(np.maximum(w, floor[:,None]))[:,None,:])@v.transpose(0,2,1)


class GeometryFeatures:
    """Source-fitted static feature map; no labels, classifier or online state."""
    def __init__(self, arm):
        if arm not in ARMS: raise ValueError('Unknown geometry arm')
        self.arm = arm

    def fit_training(self, C, *, row_ids, partition):
        if hasattr(self, 'feature_mean'): raise ValueError('Do not overwrite fitted features')
        if not isinstance(partition, GeometryPartition): raise ValueError('Explicit partition required')
        ids = tuple(tuple(x) for x in row_ids)
        if ids != partition.train_ids:
            raise ValueError('Exact ordered training IDs required; no validation/outer fitting')
        C = validate_covariances(C)
        if len(C) != len(ids): raise ValueError('Covariance/ID count mismatch')
        self.reference = C.mean(axis=0)
        w, v = np.linalg.eigh(self.reference)
        self.inverse_root = (v*(1/np.sqrt(w)))@v.T
        self.log_reference = matrix_log(C).mean(axis=0)
        features = self._unscaled(C)
        self.feature_mean = features.mean(axis=0)
        self.feature_scale = features.std(axis=0)
        self.feature_scale[self.feature_scale == 0] = 1.
        if not np.isfinite(features).all(): raise ValueError('Nonfinite feature')
        self.provenance = {'arm': self.arm, 'partition_sha256': partition.sha256,
                           'training_ids_sha256': digest(ids),
                           'training_covariances_sha256': hashlib.sha256(C.tobytes()).hexdigest(),
                           'reference': 'arithmetic training covariance mean',
                           'normalization': 'training mean/population std; zero std=1'}
        for name in ('reference', 'inverse_root', 'log_reference', 'feature_mean', 'feature_scale'):
            getattr(self, name).setflags(write=False)
        return self

    def _unscaled(self, C):
        if self.arm == 'logeuclidean':
            return _vectorize(matrix_log(C)-self.log_reference)
        W = self.inverse_root@C@self.inverse_root
        # Whitened matrices are dimensionless. Same fixed relative/absolute
        # eigenvalue safeguard is numerical only, never tuned on validation.
        return _vectorize(matrix_log(W))

    def transform(self, C):
        if not hasattr(self, 'feature_mean'): raise ValueError('Features not fitted')
        f = (self._unscaled(validate_covariances(C))-self.feature_mean)/self.feature_scale
        if not np.isfinite(f).all(): raise ValueError('Nonfinite transformed feature')
        return f


def select_source_C(scores):
    """Caller supplies complete source-OOF cell scores, never outer scores."""
    if set(scores) != set(C_GRID): raise ValueError('Complete fixed C grid required')
    if any(not np.isfinite(v) or not 0 <= v <= 1 for v in scores.values()):
        raise ValueError('Invalid source score')
    winner = C_GRID[0]
    for c in C_GRID[1:]:
        if scores[c] > scores[winner]+1e-12: winner = c
    return winner

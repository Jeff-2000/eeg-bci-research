"""Evaluator-side provenance. Never pass these records to a predictor."""
from dataclasses import dataclass
import math
import re


@dataclass(frozen=True)
class WindowRecord:
    dataset_version: str
    subject_id: str
    session_id: str
    run_id: str
    interface: str
    trial_id: str
    cue_onset: float
    source_start: float
    source_stop: float
    source_sha256: str
    label: int

    def __post_init__(self):
        for name in ('dataset_version', 'subject_id', 'session_id', 'run_id', 'interface', 'trial_id'):
            if not isinstance(getattr(self, name), str) or not getattr(self, name):
                raise ValueError(f'Invalid {name}')
        if not re.fullmatch('[0-9a-f]{64}', self.source_sha256):
            raise ValueError('Expected lower-case SHA256')
        if type(self.label) is not int or self.label not in (0, 1, 2):
            raise ValueError('Invalid class')
        times = (self.cue_onset, self.source_start, self.source_stop)
        if any(isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(t) for t in times):
            raise ValueError('Invalid source timing')
        if self.source_start < 0 or self.source_stop <= self.source_start:
            raise ValueError('Invalid source interval')

    @property
    def uid(self):
        return (self.dataset_version, self.subject_id, self.session_id, self.run_id, self.trial_id)

    @property
    def cell(self):
        return (self.subject_id, self.session_id, self.interface)

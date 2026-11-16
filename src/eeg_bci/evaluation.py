"""Chronological replay with a pristine deep copy per session."""
from copy import deepcopy
from dataclasses import dataclass
from .contracts import validate_predictions, validate_window


@dataclass(frozen=True)
class SessionStream:
    subject_id: str
    session_id: str
    # Each entry is ((numeric run order, cue onset), model-facing X).
    windows: tuple


def replay_sessions(model, streams, *, check_inputs=True):
    """Return evaluator-side keyed predictions; only X enters model.predict.

    Unlike a global streaming singleton, the original model is never mutated.
    Reset is called after copying, matching the documented organizer contract.
    This cannot detect forbidden globals, external state, or dishonest reset
    implementations: separate tests and inspection must audit actual models.
    """
    output = {}
    for stream in streams:
        key = (stream.subject_id, stream.session_id)
        if key in output:
            raise ValueError('Duplicate session stream')
        order = [item[0] for item in stream.windows]
        if not order or order != sorted(order) or len(set(order)) != len(order):
            raise ValueError('Expected unique chronological windows')
        predictor = deepcopy(model)
        if hasattr(predictor, 'reset_state'):
            predictor.reset_state()
        predictions = []
        for _, x in stream.windows:
            if check_inputs:
                validate_window(x)
            predictions.append(validate_predictions(predictor.predict(x))[0])
        output[key] = predictions
    return output

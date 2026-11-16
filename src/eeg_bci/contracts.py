"""Model-facing validation; metadata and signal provenance are checked upstream."""
import math
from numbers import Integral, Real


def validate_window(window, *, channels=41, samples=480):
    """Require one finite numeric window of shape (1, channels, samples).

    Accept nested lists or array/tensor objects exposing tolist(). This checks
    numerical structure, not units, montage or preprocessing provenance.
    """
    values = window.tolist() if hasattr(window, 'tolist') else window
    if not isinstance(values, (list, tuple)) or len(values) != 1:
        raise ValueError('Expected a single-window batch')
    if not isinstance(values[0], (list, tuple)) or len(values[0]) != channels:
        raise ValueError('Unexpected channel count')
    for channel in values[0]:
        if not isinstance(channel, (list, tuple)) or len(channel) != samples:
            raise ValueError('Unexpected sample count')
        if any(isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v) for v in channel):
            raise ValueError('Nonfinite or nonnumeric input')
    return window


def validate_predictions(prediction, *, batch_size=1):
    values = prediction.tolist() if hasattr(prediction, 'tolist') else prediction
    if not isinstance(values, (list, tuple)) or len(values) != batch_size:
        raise ValueError('Expected predictions with shape (B,)')
    if any(isinstance(v, bool) or not isinstance(v, Integral) or v not in (0, 1, 2) for v in values):
        raise ValueError('Expected integer class indices 0, 1 or 2')
    return [int(v) for v in values]

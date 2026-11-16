"""Equal participant/session/interface cell scoring with class-union semantics.

The validated public API rejects empty evaluations; unlike some organizer
helpers it does not return NaN for empty input. Valid nonempty score semantics
must be compared with pinned organizer code before claiming official parity.
"""
from collections import defaultdict
from statistics import fmean
from .contracts import validate_predictions


def balanced_accuracy(y_true, y_pred):
    truth, pred = list(y_true), list(y_pred)
    if not truth or len(truth) != len(pred):
        raise ValueError('Expected nonempty equally sized label vectors')
    truth = validate_predictions(truth, batch_size=len(truth))
    pred = validate_predictions(pred, batch_size=len(pred))
    recalls = []
    for label in sorted(set(truth) | set(pred)):
        support = sum(y == label for y in truth)
        hits = sum(y == label and p == label for y, p in zip(truth, pred))
        recalls.append(hits / support if support else 0.0)
    return fmean(recalls)


def score_cells(y_true, y_pred, cells):
    """Return official-style cell mean and explicit diagnostic aggregations.

    cells contains (subject_id, session_id, interface) tuples, one per prediction.
    Session mean recomputes recall over all interfaces within each session.
    """
    truth, pred, keys = list(y_true), list(y_pred), list(cells)
    if not truth or len(truth) != len(pred) or len(truth) != len(keys):
        raise ValueError('Expected nonempty matching truth/prediction/cell vectors')
    balanced_accuracy(truth, pred)  # Validate every class, including predicted-only.
    grouped, sessions = defaultdict(list), defaultdict(list)
    for i, key in enumerate(keys):
        if not isinstance(key, tuple) or len(key) != 3 or any(not isinstance(k, str) or not k for k in key):
            raise ValueError('Cell keys require three nonempty strings')
        grouped[key].append(i)
        sessions[key[:2]].append(i)
    def score(indices):
        return balanced_accuracy([truth[i] for i in indices], [pred[i] for i in indices])
    per_cell = {key: score(indices) for key, indices in sorted(grouped.items())}
    per_session = {key: score(indices) for key, indices in sorted(sessions.items())}
    return {'cell_mean': fmean(per_cell.values()), 'per_cell': per_cell,
            'session_mean': fmean(per_session.values()), 'per_session': per_session,
            'pooled_balanced_accuracy': balanced_accuracy(truth, pred),
            'accuracy': fmean(y == p for y, p in zip(truth, pred)), 'n_windows': len(truth)}

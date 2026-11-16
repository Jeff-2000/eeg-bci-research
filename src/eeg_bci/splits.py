"""Explicit partitions with source-interval/trial and participant integrity checks."""


def subject_partition(records, *, train_subjects, valid_subjects=(), test_subjects=()):
    """Partition by supplied identities; never infer a reference split from a seed."""
    groups = {'train': set(train_subjects), 'valid': set(valid_subjects), 'test': set(test_subjects)}
    for a, aa in groups.items():
        for b, bb in groups.items():
            if a != b and aa & bb:
                raise ValueError('Participant overlap across partitions')
    result = {name: [] for name in groups}
    observed = set()
    for record in records:
        choices = [name for name, subjects in groups.items() if record.subject_id in subjects]
        if len(choices) != 1:
            raise ValueError(f'Unassigned participant: {record.subject_id}')
        observed.add(record.subject_id)
        result[choices[0]].append(record)
    if observed != set.union(*groups.values()):
        raise ValueError('Requested participant missing from records')
    validate_partition(result, subject_disjoint=True)
    return result


def validate_partition(partitions, *, subject_disjoint=False):
    """Reject duplicate IDs, cross-partition runs, and overlapping source windows.

    A cryptographic duplicate source assigned multiple identities is rejected.
    Identity aliases not evident from file hashes still require data auditing.
    """
    seen_ids, source_owners, sources, subjects, runs = set(), {}, {}, {}, {}
    for name, records in partitions.items():
        for r in records:
            if r.uid in seen_ids:
                raise ValueError('Duplicate trial/window identity')
            seen_ids.add(r.uid)
            if subject_disjoint and r.subject_id in subjects and subjects[r.subject_id] != name:
                raise ValueError('Participant overlap')
            subjects[r.subject_id] = name
            run = (r.subject_id, r.session_id, r.run_id)
            if run in runs and runs[run] != name:
                raise ValueError('Run crossing partitions')
            runs[run] = name
            owner = (r.subject_id, r.session_id, r.run_id)
            if r.source_sha256 in source_owners and source_owners[r.source_sha256] != owner:
                raise ValueError('Same source recording assigned different identities')
            source_owners[r.source_sha256] = owner
            for start, stop, previous in sources.setdefault(r.source_sha256, []):
                if previous != name and r.source_start < stop and start < r.source_stop:
                    raise ValueError('Overlapping windows crossing partitions')
            sources[r.source_sha256].append((r.source_start, r.source_stop, name))
    return True


def chronological_partition(records, *, subject, train_sessions, test_session):
    """Explicit single-person forward split; numeric session order is required."""
    if not train_sessions or any(int(s) >= int(test_session) for s in train_sessions):
        raise ValueError('Training sessions must precede test session')
    selected = [r for r in records if r.subject_id == subject]
    parts = {'train': [r for r in selected if r.session_id in train_sessions],
             'test': [r for r in selected if r.session_id == test_session]}
    if not all(parts.values()):
        raise ValueError('Missing training or evaluation session')
    if {r.session_id for r in parts['train']} != set(train_sessions):
        raise ValueError('Missing requested training session')
    validate_partition(parts)
    return parts

"""Strict source-only screen plumbing; no outer scoring or deployment selection."""
import json
import zipfile
import numpy as np
from .geometry_ablation import ARMS, C_GRID, GeometryPartition, select_source_C
from .metadata import WindowRecord
from .metrics import score_cells
from .provenance import sha256_file


def bind_partitions(cfg, manifest, metadata):
    rows = metadata['windows']
    ids = [r['window_id'] for r in rows]
    if len(ids) != len(set(ids)): raise ValueError('Duplicate metadata IDs')
    records = [WindowRecord(**{k:r[k] for k in WindowRecord.__dataclass_fields__}) for r in rows]
    source = set(cfg['source_subjects']); excluded = set(cfg['excluded_subjects'])
    if source & excluded or source | excluded != {r.subject_id for r in records}:
        raise ValueError('Invalid source/excluded identities')
    source_indices = [i for i,r in enumerate(records) if r.subject_id in source]
    parts=[]; coverage=[]
    if len(manifest['folds']) != 3: raise ValueError('Expected three folds')
    for f, group in zip(manifest['folds'],cfg['validation_groups'],strict=True):
        train=[i for i,r in enumerate(records) if r.subject_id in source-set(group)]
        valid=[i for i,r in enumerate(records) if r.subject_id in set(group)]
        held=[i for i,r in enumerate(records) if r.subject_id in excluded]
        if train != f['train_indices'] or valid != f['validation_indices']:
            raise ValueError('Frozen index membership/order mismatch')
        if [ids[i] for i in train] != f['train_ids'] or [ids[i] for i in valid] != f['validation_ids']:
            raise ValueError('Frozen row-ID mismatch')
        part=GeometryPartition(tuple(records[i] for i in train),tuple(records[i] for i in valid),tuple(records[i] for i in held))
        if part.sha256 != f['partition_sha256']: raise ValueError('Partition hash mismatch')
        parts.append(part); coverage.extend(valid)
    if sorted(coverage) != source_indices: raise ValueError('Incomplete or duplicated source OOF coverage')
    return records, source_indices, parts


def load_source_windows(path, rows, source_indices):
    """Decode only source signal rows from NPZ; excluded bytes are discarded.

    ZIP decompression and whole-file hashing touch the archive bytes, but no
    excluded signal array enters numerical preprocessing or model selection.
    """
    if len(set(source_indices)) != len(source_indices) or source_indices != sorted(source_indices):
        raise ValueError('Source indices must be unique and ordered')
    with np.load(path,allow_pickle=False) as archive:
        ids=archive['window_ids']; labels=archive['y']
    if ids.tolist() != [r['window_id'] for r in rows]: raise ValueError('NPZ row-ID mismatch')
    if labels.tolist() != [r['label'] for r in rows]: raise ValueError('NPZ label mismatch')
    with zipfile.ZipFile(path) as archive, archive.open('X.npy') as stream:
        version=np.lib.format.read_magic(stream)
        if version==(1,0): shape,fortran,dtype=np.lib.format.read_array_header_1_0(stream)
        elif version==(2,0): shape,fortran,dtype=np.lib.format.read_array_header_2_0(stream)
        else: raise ValueError('Unsupported NPY version')
        if shape!=(len(rows),41,480) or fortran or dtype.kind!='f': raise ValueError('Invalid signal storage')
        out=np.empty((len(source_indices),41,480),dtype=dtype)
        lookup={v:k for k,v in enumerate(source_indices)}; size=41*480*dtype.itemsize
        for i in range(len(rows)):
            raw=stream.read(size)
            if len(raw)!=size: raise ValueError('Truncated signal data')
            if i in lookup: out[lookup[i]]=np.frombuffer(raw,dtype=dtype).reshape(41,480)
        if stream.read(1): raise ValueError('Unexpected trailing signal bytes')
    if not np.isfinite(out).all(): raise ValueError('Nonfinite source signals')
    return out,labels[source_indices]


def complete_scores(predictions, source_rows):
    """Reject every incomplete/duplicate/wrong-fold candidate before selection."""
    expected={r['window_id']:r for r in source_rows}
    if len(expected)!=len(source_rows): raise ValueError('Duplicate source rows')
    scores={}; details={}
    for arm in ARMS:
        scores[arm]={}
        for c in C_GRID:
            rows=[r for r in predictions if r['arm']==arm and r['C']==c]
            ids=[r['window_id'] for r in rows]
            if len(ids)!=len(set(ids)) or set(ids)!=set(expected): raise ValueError('Incomplete/duplicate OOF predictions')
            for r in rows:
                e=expected[r['window_id']]
                if r['truth']!=e['label'] or r['fold']!=e['fold'] or r['subject_id']!=e['subject_id']:
                    raise ValueError('OOF provenance mismatch')
            score=score_cells([r['truth'] for r in rows],[r['prediction'] for r in rows],
                              [(expected[r['window_id']]['subject_id'],expected[r['window_id']]['session_id'],expected[r['window_id']]['interface']) for r in rows])
            scores[arm][c]=score['cell_mean']
            details[f'{arm}/C={c:g}']={'cell_mean':score['cell_mean'],'per_cell':[{'cell':list(k),'score':v} for k,v in score['per_cell'].items()],'n_windows':len(rows)}
    if len(predictions)!=6*len(expected): raise ValueError('Unexpected candidate predictions')
    return {'scores':details,'selected_C':{arm:select_source_C(scores[arm]) for arm in ARMS}}

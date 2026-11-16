"""Explicit local fit/evaluation of audited prepared windows; never downloads data.

Use only after recording an approved budget and frozen split manifest. Prepared
NPZ contains X (microvolts, N/41/480), y, and unique window_ids (Unicode).
Split JSON contains train_ids, evaluation_ids and approved training minutes.
This command does not perform hyperparameter selection.
"""
from pathlib import Path
import argparse
import csv
import json
import math
import os
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from eeg_bci.provenance import sha256_file, write_json


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--windows', type=Path, required=True)
    ap.add_argument('--split', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--kind', choices=['spectral', 'logeuclidean'], required=True)
    ap.add_argument('--C', type=float, default=1.0)
    ap.add_argument('--seed', type=int, default=33)
    ap.add_argument('--data-class', choices=['real', 'synthetic-fixture'], required=True)
    args = ap.parse_args()
    if args.out.exists():
        ap.error('Output already exists; preserve previous runs with a new identifier')
    if args.C <= 0:
        ap.error('C must be positive')
    split = json.loads(args.split.read_text())
    if type(split.get('approved_training_minutes')) not in (int, float) or not math.isfinite(split['approved_training_minutes']) or split['approved_training_minutes'] <= 0:
        ap.error('Split must record an actual positive approved_training_minutes budget')
    if split.get('units') != 'microvolts' or split.get('sampling_rate_hz') != 120:
        ap.error('Require audited microvolt/120Hz input metadata')
    channels = split.get('channel_names', [])
    if len(channels) != 41 or len(set(channels)) != 41 or not split.get('channel_order_verified'):
        ap.error('Require 41 distinct verified channel names in source order')
    for variable in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS']:
        os.environ[variable] = '2'
    import numpy as np
    from eeg_bci.classical import ClassicalDecoder
    with np.load(args.windows, allow_pickle=False) as data:
        X, y, ids = data['X'], data['y'], data['window_ids']
    if ids.dtype.kind not in 'US' or len(set(ids.tolist())) != len(ids):
        ap.error('window_ids must be unique text identifiers')
    if X.shape != (len(ids), 41, 480) or y.shape != (len(ids),):
        ap.error('Mismatched X/y/ID dimensions')
    train, evaluation = split['train_ids'], split['evaluation_ids']
    if not train or not evaluation or set(train) & set(evaluation):
        ap.error('Require nonempty disjoint train/evaluation IDs')
    if len(set(train)) != len(train) or len(set(evaluation)) != len(evaluation):
        ap.error('Duplicate partition IDs')
    index = {uid: i for i, uid in enumerate(ids.tolist())}
    if not set(train + evaluation) <= index.keys():
        ap.error('Unknown split IDs')
    # Require group validation from the separately audited frozen metadata manifest.
    from eeg_bci.metadata import WindowRecord
    from eeg_bci.splits import validate_partition
    manifest_path = (args.split.parent / split['metadata_manifest_path']).resolve()
    if sha256_file(manifest_path) != split['metadata_manifest_sha256']:
        ap.error('Metadata manifest hash mismatch')
    manifest = json.loads(manifest_path.read_text())
    if manifest['prepared_windows_sha256'] != sha256_file(args.windows):
        ap.error('Prepared-window archive hash mismatch')
    if manifest['channel_names'] != channels or not manifest.get('channel_order_source'):
        ap.error('Channel metadata mismatch or missing canonical-order source locator')
    if manifest['data_class'] != args.data_class:
        ap.error('Real/synthetic classification mismatch')
    rows = manifest['windows']
    if len({r['window_id'] for r in rows}) != len(rows):
        ap.error('Duplicate metadata window IDs')
    records = {r['window_id']: WindowRecord(**{k: v for k, v in r.items() if k != 'window_id'}) for r in rows}
    if not set(train + evaluation) <= records.keys():
        ap.error('Missing partition metadata')
    regime = split['regime']
    if regime not in ('participant-disjoint', 'later-session'):
        ap.error('Unknown evaluation regime')
    validate_partition({'train': [records[i] for i in train], 'test': [records[i] for i in evaluation]},
                       subject_disjoint=regime == 'participant-disjoint')
    if regime == 'later-session':
        for uid in evaluation:
            target = records[uid]
            earlier = [records[t] for t in train if records[t].subject_id == target.subject_id]
            if any(int(r.session_id) >= int(target.session_id) for r in earlier):
                ap.error('Future or current target session in training')
    if any(int(y[index[i]]) != records[i].label for i in train + evaluation):
        ap.error('Labels disagree with audited metadata')
    if os.environ.get('EEG_BCI_TIMEBOX_WORKER') != '1':
        import subprocess, signal
        env = dict(os.environ, EEG_BCI_TIMEBOX_WORKER='1')
        training_lock = None
        if args.data_class == 'real':
            from eeg_bci.resources import acquire_training_lock
            training_lock = acquire_training_lock()
        process = subprocess.Popen([sys.executable, __file__, *sys.argv[1:]], env=env, start_new_session=True)
        try:
            if args.data_class == 'real':
                from eeg_bci.resources import wait_guarded
                code = wait_guarded(process, 60 * min(split['approved_training_minutes'], 120))
            else:
                code = process.wait(timeout=60 * min(split['approved_training_minutes'], 120))
        except (subprocess.TimeoutExpired, TimeoutError, RuntimeError) as interruption:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL); process.wait()
            write_json(args.out / 'run.json', {'status': 'time_limit_exceeded', 'approved_training_minutes': split['approved_training_minutes'], 'data_class': args.data_class, 'reason': str(interruption)})
            raise SystemExit(124)
        raise SystemExit(code)
    args.out.mkdir(parents=True)
    record = dict(status='running', kind=args.kind, C=args.C, seed=args.seed,
                  input_sha256=sha256_file(args.windows), split_sha256=sha256_file(args.split),
                  training_ids=train, evaluation_ids=evaluation, data_class=args.data_class)
    write_json(args.out / 'run.json', record)
    started = time.monotonic()
    try:
        model = ClassicalDecoder(args.kind, C=args.C, seed=args.seed)
        model.fit(X[[index[i] for i in train]], y[[index[i] for i in train]], training_ids=train)
        # No outcome-driven tuning; preserve selected frozen estimator.
        model.save(args.out / 'model')
        with (args.out / 'predictions.csv').open('w', newline='') as stream:
            writer = csv.writer(stream); writer.writerow(['window_id', 'truth', 'prediction'])
            for uid in evaluation:
                i = index[uid]; prediction = int(model.predict(X[i:i+1])[0])
                writer.writerow([uid, int(y[i]), prediction])
        record.update(status='completed', elapsed_seconds=time.monotonic() - started)
    except Exception as exc:
        record.update(status='failed', error=f'{type(exc).__name__}: {exc}', elapsed_seconds=time.monotonic()-started)
        write_json(args.out / 'run.json', record)
        raise
    write_json(args.out / 'run.json', record)

if __name__ == '__main__':
    main()

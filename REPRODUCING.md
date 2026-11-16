# Operating and reproduction boundaries

## Data contract

Supply your own lawfully obtained prepared NPZ containing X in microvolts, shape (N,41,480), integer y in {0,1,2}, and unique Unicode window_ids. Obtain and verify canonical channel order, reference, acquisition provenance and preprocessing independently. This snapshot supplies neither raw preprocessing/data-download tooling nor a certified live-device adapter.

The classical runner requires a split JSON with nonempty disjoint train_ids/evaluation_ids, positive approved_training_minutes, units=microvolts, sampling_rate_hz=120, 41 channel_names, channel_order_verified=true, regime=participant-disjoint or later-session, and metadata_manifest_path/hash. The manifest binds prepared_windows_sha256, data_class=real, channel_names, channel_order_source, and windows metadata. WindowRecord defines required evaluator fields. Its UID/grouping information is never a predictor input.

## Inspect before execution

```sh
.venv/bin/python scripts/run_classical.py --help
.venv/bin/python scripts/guarded_command.py --help
```

A later operator-authorized classical fit can use:

```sh
.venv/bin/python scripts/run_classical.py \
  --windows data/prepared/windows.npz --split configs/approved-split.json \
  --out runs/NEW_UNIQUE_RUN --kind logeuclidean --C 0.1 --seed 33 --data-class real
```

Paths are illustrative: no split/data is shipped and this command is not immediately runnable. Preserve old outputs. C=0.1 is an example, not a validated optimum. Select hyperparameters only from source development data; never tune on final assessment people. The runner supervises real computation itself: do not wrap it in a second lock-acquiring guard. No automatic acquisition, installation or upload occurs on module import.

The historical local safety policy is conservative: one job, two numerical threads, at most 120 minutes, AC power, <=70% sustained aggregate CPU, <=10 decimal GB managed data/environment/output, >=10 GiB free reserve, and 4 GiB worker-RSS stop. RSS does not account for all system/GPU memory. macOS process monitoring must work. Linux without mains telemetry requires truthful operator attestation; do not bypass monitoring. These resource settings do not certify hardware performance. Operators must set a smaller explicit time budget when appropriate.

## What cannot be reproduced from this snapshot alone

Trained model inference needs weights, which are absent. Complete neural/fusion studies require external data, exact approved splits, configurations, fit orchestration, calibration provenance and weights, which are not released here. The included modules expose algorithms; they do not establish end-to-end empirical reproduction. No A100/deployed-worker acceptance is certified. External source identifiers are provided for manual investigation; no restoration/download is automatic.

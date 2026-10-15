> **Not in use (2026-10-15).** This package and its AWS stacks (`patrol-prod`, `patrol-dev`) are kept but
> no longer used. Patrol and `csv/dt=` uploads are now processed by the original pipeline in `src/`
> (see `src/patrol_processor.py` and `Documentations/PATROL_PROCESSING.md`). Nothing in `src/` imports this
> package.

# AI Patrol ingest (`patrol/`)

Turns what the phones upload to `s3://rdcm.s3` (Patrol clips and detections with JSON sidecars, plus the
append-only sensor CSV parts) into DynamoDB items that feed the dashboard. It is independent of the legacy
GPU pipeline in `src/` and only ever **reads** S3.

Spec: `PIPELINE_HANDOFF.md`. Reference tools: `Sensors_prod/aws/tools/process_s3.py` and `phone_sim.py`.

## What it reads

Only these keys (everything else is ignored or, if it sits under the two prefixes, reported as `unrecognized_key`):

```
patrol/dt=D/device=ID/clips/<D>_<HH-mm-ss-SSS>.mp4 | .json
patrol/dt=D/device=ID/detections/<HH-mm-ss-SSS>.jpg | .json
csv/dt=D/device=ID/<D>.part-<12-digit start byte>.csv
```

`dt` is the capture day in IST, `ID` a 32-hex install id. Production runs use an empty root, so
`_pipeline_test/...` is never even listed; a test run sets `--root _pipeline_test/<run>/`.

## How a run works

1. **Discover**: list `patrol/dt=` and `csv/dt=` (current versions only) and pick work by mode:
   - `incremental`: objects with `LastModified > checkpoint - 1 h`. Never "what is today":
     a phone can upload a three-week-old day at any time.
   - `sweep`: everything, diffed against the ETags stored in DynamoDB; repairs anything missed. This is what the
     dashboard's "Process uploads" button runs (there is no schedule; see `infra/README.md`).
   - `reprocess`: re-run selected `--device` / `--dt` unconditionally (e.g. after a code change).
2. **Events** (a JSON plus its media): the sidecar is validated (schema v1/v2, required fields, IST day of
   `timestamp_ms` equals `dt=`, v2 device id, GPS sanity, boxes within 0-1, duplicate triggers removed), the
   media is checked (ffprobe for clips, JPEG header for stills) and the event is upserted. A JSON is the
   "complete" marker: media without JSON is left alone until it is 24 h old, then reported as an orphan.
3. **CSV days**: all parts of a (device, day) are streamed in offset order, repeated headers dropped, offsets
   checked for gaps/overlaps (part N>0 consumed = size minus its header copy), and the day is aggregated.
   Rows within ±2 s of each event become that event's `sensor` evidence. A day is rebuilt whenever a new
   part arrives **or** a new event lands on it.
4. **Rollups**: per device-day and per device, recomputed from the items (never incremented).
5. **Checkpoint**: the newest `LastModified` seen, but never past an object that failed, so it is retried.

One run at a time (a lease in the ingest-state table). A failing object never stops the batch.

## DynamoDB (`patrol-<stage>-*`, on-demand)

| Table | Key | Holds |
|---|---|---|
| `events` | `pk = device#dt`, `sk = <timestamp_ms 13 digits>#<event_id>`; GSI `ByDay` (`dt`, `timestamp_ms`) | one item per clip/detection: time (UTC ms + IST clock/hour), GPS + H3 cells (r7, r9), triggers / classes / voice categories, clip or image metadata, boxes, S3 keys + ETags, `media_status`, upload lag, `issues`, and `sensor` (rows, Pothole=1 rows, gyro RMS/peak, accel deviation, nearest CSV fix, 100 ms signal) |
| `device-day` | `device`, `dt` | CSV aggregates (rows per sensor, first/last ms, active minutes/hours, Pothole=1 rows, GPS coverage, distance, gaps, part list) and event rollups (by kind, source, class, voice category, hour; sensor triggers corroborated by the CSV) |
| `devices` | `device` | first/last day, days active, totals, last seen, last upload, app version |
| `ingest-state` | `scope` | `checkpoint` (watermark + last run stats) and `lease` |
| `quarantine` | `s3_key` (or a CSV day prefix) | open/resolved data-quality issues with first/last seen; resolved entries expire after 30 days (TTL `expires_at`) |

Detections carry no `event_id`, so theirs is `det_<file stem>`. Every write is deterministic, so re-running
any range is safe. Each step only rewrites the attributes it owns (the CSV step owns `sensor`).

### Issue codes

- **Errors** (the object is not ingested): `bad_json`, `unsupported_schema`, `missing_field`, `kind_mismatch`,
  `bad_timestamp`, `misfiled_partition`, `device_mismatch`, `unrecognized_key`, `csv_unsupported_format`.
- **Warnings** (ingested and flagged): `timestamp_iso_no_offset`, `bad_gps`, `unknown_trigger`, `unknown_class`,
  `box_out_of_range`, `detection_count_mismatch`, `media_missing`, `media_unreadable`, `media_mismatch`,
  `orphan_media`, `csv_gap`, `csv_overlap`, `csv_header_changed`, `csv_bad_rows`.

An entry resolves itself as soon as the object is processed cleanly (late media arrives, a missing CSV part
shows up, a corrected JSON is re-uploaded).

## Running it

```bash
cd BatchProcessingCV
python3 -m venv patrol/.venv && source patrol/.venv/bin/activate
pip install -r patrol/requirements-dev.txt      # ffprobe/ffmpeg must be on PATH (brew install ffmpeg)

python -m pytest patrol/tests                   # offline: moto, never touches AWS

# whole pipeline offline on a local copy of S3 (relative paths = keys), results in patrol/_local/
python -m patrol.tools.local_run --mirror ../_s3_samples
python -m patrol.tools.local_run --mirror ../_s3_samples --root _pipeline_test/e2e-1790862971/

# against AWS (tables must exist; reads S3, writes only the stage's tables)
python -m patrol.run --stage dev --root _pipeline_test/e2e-1790862971/ --dry-run
python -m patrol.run --stage dev --mode sweep
```

Every option can come from the environment (`PATROL_STAGE`, `PATROL_MODE`, `PATROL_ROOT`, `PATROL_BUCKET`,
`AWS_REGION`). The command prints one JSON summary line and exits 1 if any object failed. `--stage prod`
refuses a test root.

## What the real data looks like (dev run, 2026-10-05)

- `csv/dt=` holds three header generations, all handled: current (`...,BatteryTempC,ThermalStatus,TimestampMs`),
  September 2026 (no `TimestampMs`), March-May 2026 (no battery/thermal/`TimestampMs`). Files without
  `TimestampMs` use the IST `Time` fallback for every row (`csv_rows_time_fallback`).
- Sampling differs by phone: about 21 rows/s on the current test phone, about 200 rows/s on device `96eed94b...`.
  A busy day-file is ~1.2 M rows / 93 MB. The whole backlog (4.3 M rows, 338 MB) took 52 s on 0.5 vCPU / 2 GB.
- `Pothole=1` rates on old files range from 0-7% on most days to 21-75% on a few (2026-03-09/10/12, 2026-09-15).
  These look like an older trigger rule or bench tests, so pothole-flag counts from files without `TimestampMs`
  should not be compared with current ones (`csv_header` tells them apart).

## Known limitations

- Events within 2 s of IST midnight only join rows from their own day's CSV; the rows just past
  midnight live in the next day's file.
- `csv_complete` is not stored. A day is complete when its IST day has ended, `csv_gaps` is empty and no part is
  expected any more; the API derives it from `csv_gaps`, `csv_last_upload_ms` and the date.
- Media checks are reused while the media ETag and `PIPELINE_VERSION` are unchanged; bump the version and run
  `reprocess` to force a re-check.

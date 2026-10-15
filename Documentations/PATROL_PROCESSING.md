# AI Patrol and capture-day sensor log processing

Part of the original batch pipeline (`src/main.py` → `BatchProcessor`). It processes the uploads the
current Android app makes, which the legacy `videos/<dd-MM-yyyy>/` path never read:

```
patrol/dt=D/device=ID/clips/<D>_<HH-mm-ss-SSS>.mp4 | .json      event clip (~1-7 s, 1280x720, ~5 fps) + sidecar
patrol/dt=D/device=ID/detections/<HH-mm-ss-SSS>.jpg | .json     pristine frame + phone boxes/metadata
csv/dt=D/device=ID/<D>.part-<12-digit start byte>.csv           continuous sensor log, append-only parts
```

`D` is the capture day in IST and `ID` the 32-hex install id. Code: `src/patrol_processor.py` plus
`src/data/patrol_keys.py`, `src/processing/patrol_sidecar.py`, `src/processing/patrol_media.py`,
`src/processing/sensor_day.py`.

## How it runs

`BatchProcessor.run()` runs the parts listed in `PIPELINE_MODES`:

| Mode | What | Default |
|---|---|---|
| `patrol` | the capture-day uploads above | on |
| `legacy` | the original `videos/<dd-MM-yyyy>/` + `csv/<dd-MM-yyyy>/` processing | off |

Both share the same S3/DynamoDB managers, YOLO models (`best_Pothole.pt`, `best_Congestion.pt`),
`SensorAnalyzer` ride formulas, H3 hex aggregation and geocoder.

Work is found by **listing S3**, not by date, so a day uploaded weeks late is still processed. Every
event and every CSV day is checkpointed in `road_processed_videos` (`device_id` + `video_key`
`patrol#<dt>#<clip|detection>#<stem>` or `csv#<dt>`), so a second run does nothing unless an upload
changed (a sidecar re-uploaded, media arriving after its sidecar, or a new CSV part).

## What it does per event

1. **Sidecar.** Schema v1 and v2. Rejected (checkpointed as `skipped` with the reason) when the
   JSON is unreadable, the kind does not match the folder, `timestamp_ms` is not on the `dt` day in IST
   (`wrong_day`), or a box is outside 0-1. Repeated CV triggers are dropped.
2. **Orientation.** The clips' container rotation tag is wrong when the phone is held in landscape.
   Frames are decoded raw and rotated clockwise by `clip.rotation_hint_deg - 90` (hint 90 → as is,
   hint 270 → 180°). Detection photos from landscape sessions are rotated 90° counter-clockwise; the
   phone's boxes are rotated with them.
3. **Server CV.** Both legacy YOLO models run on every frame (clips) or the photo, giving potholes,
   bad road, barricades and vehicle counts (`BatchProcessor._aggregate_metrics`). For photos the
   server's pothole boxes are matched to the phone's (IoU).
4. **Sensor evidence.** Rows within ±2 s of `timestamp_ms` from that day's CSV: ride metrics
   (same formulas as `SensorAnalyzer`), accel/gyro peaks, `Pothole=1` rows. When the sidecar has no
   GPS, the nearest real CSV fix within 30 s is used (`gps_source: sensor_log`).
5. **Evidence and confidence.** `evidence` lists `phone_cv`, `sensor`, `voice` (ROAD_DAMAGE) and
   `server_cv`; 3+ → `high`, 2 → `medium`, else `low`. `server_check` says whether the server model
   `confirmed` / `not_confirmed` a phone pothole, `found` one the phone did not report, or `none`.
   `event_type`: pothole, manhole, traffic_violation, garbage_dump or bump (sensor only).
6. **Writes.**
   - `road_patrol_events` (PK `device_day` = `<device>#<dt>`, SK `event_sk` = `<ts>#<kind>#<stem>`):
     everything above, plus media links.
   - Located clips and located pothole photos with readable media are aggregated **once** into the
     existing `road_{city}_damage` (H3 res 10) and, for clips, `road_{city}_congestion` (H3 res 12),
     exactly like a legacy video. Clips also get the legacy per-video report fields in
     `road_processed_videos` (lat/lon/road_condition/...).
   - Annotated copies (upright, server boxes red, phone boxes blue; clips as H.264 MP4) go to
     `processed/patrol/dt=D/device=ID/{clips,detections}/<stem>_annotated.{mp4,jpg}`.

## What it does per sensor-log day

1. Download all parts, sort by start byte, drop repeated headers, check offsets are contiguous.
2. Read all three CSV generations (with/without `BatteryTempC,ThermalStatus`, with/without
   `TimestampMs`; without it the time comes from `dt` + `Time` in IST). Old logs leave `Speed` at 0,
   so speed is derived from consecutive GPS fixes.
3. **Day stats** → `road_device_days` (PK `device_id`, SK `date`): rows, span/active/moving minutes,
   sample rate, GPS coverage, distance, average and p95 speed, `Pothole=1` rows/% /per km, battery
   temperature max/avg, thermal status counts, part gaps. The same item holds the day's event counts
   (by type, source, class, voice category, server check, confidence, hour), rejected and orphan media.
4. **Road coverage** → `road_coverage` (PK `hex_id`, H3 res 10): accelerometer averaged into 100 ms
   buckets (so 20 Hz and 200 Hz phones compare), joined to the last GPS fix within 3 s, moving
   (≥ 1.5 m/s) samples only, ≥ 2 s per cell. Roughness/spike/jerk/displacement/comfort per cell, kept per
   device-day in `days` and combined sample-weighted. `road_quality`: smooth ≤ 0.45 < fair ≤ 0.80 < rough
   (roughness index; first-pass thresholds from the Oct-5 drive, tune with more data).

City/state come from the configured geocoder (OpenCage key in `.env`), or Nominatim when no key is set.
Each lookup uses the event's (or coverage cell's) own point and is reused for the rest of its H3 cell:
res 9 (~0.1 km²) for events, res 8 (~0.7 km²) for coverage cells, which are far more numerous.

## Safety

- Nothing is ever deleted: `S3Manager.delete_object` and `DynamoDBManager.delete_table` refuse.
- The only S3 writes are under `processed/` (checked before every upload). Originals are never
  overwritten.
- `_pipeline_test/` keys are ignored unless `PATROL_KEY_ROOT` points at a test run.

## Settings (`.env`)

| Variable | Default | |
|---|---|---|
| `PIPELINE_MODES` | `patrol` | `patrol`, `legacy` or `legacy,patrol` |
| `PATROL_KEY_ROOT` | empty | e.g. `_pipeline_test/e2e-123/` to process a test upload |
| `PROCESSED_PREFIX` | `processed/` | where annotated copies go |
| `PATROL_ANNOTATE` | `true` | write annotated copies |
| `PATROL_ONLY_DATES` | empty | comma list of `yyyy-MM-dd` to limit a run |
| `PATROL_MAX_EVENTS` | `0` | stop after N events (trial runs) |
| `COVERAGE_H3_RESOLUTION` | `10` | coverage cell size |
| `CITY_LOOKUP_H3_RESOLUTION` | `9` | events: one city lookup per cell of this size |
| `COVERAGE_CITY_LOOKUP_H3_RESOLUTION` | `8` | coverage cells: one city lookup per cell of this size |

## Dashboard

The data Lambda (`web_v2/lambda_data.py`, deployed as `rdcm-get-data`) serves
`?type=patrol_events`, `?type=device_days` and `?type=coverage[&city=]`; clips/photos are signed by the
existing `rdcm-get-video-url`. The main dashboard (`/dashboard`) has three map modes plus an overlay: **Road condition** (the
`road_coverage` ride-quality cells, with the camera-checked `road_{city}_damage` hexes outlined on top),
**Traffic** (`road_{city}_congestion`), **AQI** (an estimate derived from traffic + damage), and an
**Events** overlay with the Patrol pins on any mode, filterable by type. It also has a Patrol stat card,
the event detail (annotated clip/photo, evidence, sensor) and an AI Patrol panel (counts, server
verification, ride-quality summary, devices with distance and battery temperature, events without GPS).

## Running it in AWS

```
 Dashboard "Process uploads" ──POST──▶ batch_lambda (Function URL) ──StartInstances──▶ batchAMIF (g4dn.xlarge, stopped when idle)
                                                                                         │ boot: patrol-batch.service
                                                                                         ▼
                                     run_patrol_batch.sh: git pull → python src/main.py (3 h limit) → shutdown
```

- **Instance:** `batchAMIF` (`i-032521abfa3187bfa`), Deep Learning AMI (Amazon Linux 2023, Tesla T4). Code in
  `/home/ec2-user/ml-job/BatchProcessingCV`, venv `/home/ec2-user/ml-job/venv` (Python 3.9), settings in that
  folder's `.env` (AWS keys of IAM user `ec2`). Log: `/home/ec2-user/batch_runs.log`.
- **Models:** damage model `weights/rfdetr_best.pth` (RF-DETR Medium, classes crack / garbage / manhole /
  pothole; also in `s3://rdcm.s3/weights/`), vehicle model `weights/best_Congestion.pt` (YOLO). Set by
  `DAMAGE_MODEL_PATH` / `VEHICLE_MODEL_PATH` in `.env`; a `.pth` damage model loads with `rfdetr`, a `.pt` one
  with ultralytics. The previous YOLO damage model `best_Pothole.pt` stays in `weights/` (switch back by
  pointing `DAMAGE_MODEL_PATH` at it). Manholes and garbage are counted but not treated as road damage.
- **Python:** `venv312` (Python 3.12 on top of the image's PyTorch 2.9 in `/opt/pytorch`, linked through
  `opt_pytorch.pth`; torch pinned with `ml-job/torch-constraints.txt` so pip never downloads its own copy).
  rfdetr needs Python >= 3.10. The old Python 3.9 `venv` is kept as a fallback.
- **ffmpeg:** Amazon Linux has no package; the `imageio-ffmpeg` wheel's binary (with libx264) is linked to
  `~/.local/bin/ffmpeg`. There is no ffprobe; frame size comes from OpenCV.
- **Boot service:** `aws/batch_instance/patrol-batch.service` (enabled) runs `run_patrol_batch.sh` on every
  boot, and the script always powers the instance off at the end, even on errors. For a maintenance boot,
  create `~/NO_AUTORUN` first (then the run and the shutdown are skipped) and delete it afterwards.
- **Trigger:** `batch_lambda` (code in `aws/batch_lambda/`). `GET` = status (instance state, cooldown, last
  run summary written by `main.py` to `road_processed_videos` `_pipeline/last_run`); `POST` = start a run.
  Refuses while the instance is not stopped and for 30 minutes after a start. Its role may only start/tag
  this one instance, describe instances and read that one item. URL CORS: sadakvision.com, localhost:3000.
- **Schedule:** `rdcm-nightly-batch` stays disabled; runs happen only from the button (or invoking
  `batch_lambda` by hand).
- **Geocoding:** the OpenCage key in the instance `.env` returns 401 (invalid), so the first failed lookup
  switches the run to Nominatim (1 request/s, one lookup per res-9 cell for events, res-8 for coverage).
- **Redo a day:** `PATROL_REPROCESS_DATES=yyyy-MM-dd[,…]` ignores the checkpoints for those days; an event is
  aggregated into the hex tables again only if its city changed.

## Testing

```bash
python -m pytest tests/test_patrol.py -q                     # unit tests, offline
python local_patrol_test.py --mirror <local copy of patrol/ and csv/> --weights <dir with the .pt files>
```

`local_patrol_test.py` loads the mirror into an in-memory S3 + DynamoDB (moto), runs the processor twice
(the second run must do nothing), checks that every original is still present and that new objects
are only under `processed/`.

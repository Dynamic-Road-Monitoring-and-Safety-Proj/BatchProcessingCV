# Patrol dashboard API

Read-only Lambda behind a Function URL (stack output `ApiUrl`). GET only, JSON responses, CORS limited to the
stack's `AllowedOrigins` (sadakvision.com, www, localhost:8080). There is no login check (decided 2026-10-05).
The API only reads, and media links are 10-minute presigned URLs for keys stored on events.

| Stage | API (`ApiUrl`) | Trigger (`TriggerUrl`) |
|---|---|---|
| prod (used by sadakvision.com) | `https://y3zgikv7r7ckwokm7lflcovpcy0bacsv.lambda-url.ap-south-1.on.aws/` | `https://4motmbyzgs736slankzv25x7je0uabnx.lambda-url.ap-south-1.on.aws/` |
| dev (includes simulator test data) | `https://so6rglxfrmc5pwl6rvstyjxwbm0ydqjf.lambda-url.ap-south-1.on.aws/` | `https://puexj7udhk577drnaya5x5vbu40edlvl.lambda-url.ap-south-1.on.aws/` |

| Request | Returns |
|---|---|
| `?type=health` | `{stage, checkpoint_ms, last_run: {last_run_status, last_run_mode, last_run_finished_ms, last_run_stats}}`. Use it for a "data as of" badge. |
| `?type=devices` | `{devices: [{device, first_dt, last_dt, days_active, events_total, csv_rows_total, distance_km_total, last_seen_ms, last_upload_ms, app_version}]}`, newest first |
| `?type=overview&from=D&to=D` (at most 92 days) | `{days: [{dt, devices_active, events_total, events_clip, events_detection, by_source, clips_by_class, detections_by_class, by_category, events_by_hour, media_missing, sensor_triggers, sensor_triggers_corroborated, csv_rows, pothole_flag_rows, distance_km, active_minutes}], device_days: [...the per-device rows, plus csv_complete]}` |
| `?type=events&dt=D[&device=ID][&kind=clip\|detection][&limit=N][&cursor=C]` | `{events: [...], cursor}`, time-ordered. Keep requesting with `cursor` until it is `null`; a page can be empty when filters are set. The list view leaves out `sensor.signal`. |
| `?type=event&pk=ID%23D&sk=SK` | `{event}`: the full item, including `sensor.signal` (`start_ms` -2000, `step_ms` 100, 41 bins of `gyro` and `accel_dev`) |
| `?type=media&pk=ID%23D&sk=SK` | `{url, expires_in_s: 600, content_type, clip, image}`. Returns 404 when the event has no media. |
| `?type=quality[&status=open\|resolved\|all]` | `{total, by_reason, by_severity, items: [{s3_key, reasons, details, severity, status, first_seen_ms, last_seen_ms}]}` |

Errors are `{error}` with 400 (bad input), 404 (no such event or media) or 405 (not GET).

`?type=health` also returns `running` (a run holds the lease right now), `last_trigger_ms` and the server's
`now_ms`.

## Trigger (`TriggerUrl`, POST only)

There is no schedule. The dashboard's **Process uploads** button POSTs here to start one sweep run.

| Response | Meaning |
|---|---|
| `202 {status: "started", task_id, started_ms}` | A run was started. It is done when `health.last_run.last_run_finished_ms >= started_ms` and `running` is false. |
| `409 {status: "already_running", now_ms}` | A run is in progress. |
| `429 {status: "cooldown", retry_after_s, now_ms}` | Allows one start per 5 minutes, so the public URL can't run up costs. |

## Event fields the dashboard uses

- **Time:** `timestamp_ms` (UTC), `ist_time`, `hour_ist`, `dt`. Upload delay is in `upload_lag_s`.
- **Location:** `lat`/`lon` (may be null), `h3_r7`/`h3_r9`. When the sidecar had no fix, the closest CSV fix may be in `sensor.csv_lat`/`csv_lon`.
- **What happened:** `kind`; for clips `trigger_sources`, `classes`, `categories` (voice) and `triggers`; for detections `classes`, `boxes` (normalized xywh, top-left) and `image` (`width`/`height`). Draw boxes against `image.width`/`height`: real stills are portrait 720x1280. `max_confidence` covers both.
- **Media:** `media_status` is `ok`, `missing`, `unreadable` or `mismatch`. Clips already carry display rotation in the MP4, so do **not** also apply `clip.rotation_hint_deg`.
- **Sensor evidence:** `sensor.rows`, `pothole_rows`, `gyro_rms`, `gyro_peak`, `accel_dev_peak`. `sensor` is absent when that day has no CSV.
- **Quality:** `issues` holds the issue codes; see `patrol/README.md`.

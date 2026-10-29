# Dashboard Metrics Reference

What the pipeline stores for the dashboard (web_v2), with units and the rules that turn
measurements into labels. The rules live in `src/processing/road_scores.py` and
`SensorAnalyzer.calculate_ride_comfort_score`; this file only describes them.

## Tables

| Table | One row per | H3 resolution |
|---|---|---|
| `road_{city}_damage` | hexagon where a clip or pothole photo was taken | 10 (~66 m edge) |
| `road_{city}_congestion` | hexagon where a clip was taken | 12 (~9 m edge) |
| `road_coverage` | hexagon driven, from the continuous sensor log | 10 |
| `road_patrol_events` | AI Patrol clip or detection photo | - |
| `road_device_days` | phone per capture day | - |
| `road_processed_videos` | processed file (checkpoint + per-clip report) | - |

### `road_{city}_damage`

| Field | Unit / range | Meaning |
|---|---|---|
| `damage_severity_score` | 0-100 | see *Damage severity* below; mean over visits |
| `prophet_classification` | good / moderate / severe | from severity: < 30 good, 30-69 moderate, >= 70 severe (historic name, no Prophet model) |
| `total_potholes`, `total_cracks` | count | most visible at once in each clip/photo, **added up over visits** (a pothole filmed on two visits counts twice) |
| `road_damage_area_avg` | 0-1 fraction | average share of the picture covered by damage boxes |
| `damage_frequency` | 0-100 % | share of analysed frames with any damage |
| `pothole_events_count` | count | visits where the motion sensor also triggered |
| `derived_metrics` | see *Ride metrics* | sensor window of +-2 s around each event, mean over visits |
| `event_count` | count | clips/photos merged into the cell |

### `road_{city}_congestion`

| Field | Unit / range | Meaning |
|---|---|---|
| `velocity_avg` | km/h | GPS speed of the **recording vehicle**, mean over visits that had a speed; absent = unknown |
| `vehicle_count_avg`, `traffic_density` | vehicles per frame | average vehicles visible in an analysed frame |
| `peak_vehicle_count` | count | most vehicles in one frame, max over visits |
| `vehicle_composition` | % (sums to 100) | light: car, motorcycle, bicycle, cycle_rickshaw; medium: auto_rickshaw, e_rickshaw, bus; heavy: truck, tractor |
| `vehicle_detailed` | vehicles per frame | per class, lower_snake_case keys; sums to `vehicle_count_avg` |
| `congestion_level` | low / medium / high | see *Traffic level* |
| `peak_hour_flag` | bool | at least half the visits were 7-10 or 17-20 IST (`peak_hour_events` / `event_count`) |
| `velocity_events`, `peak_hour_events` | count | visits with a speed / at peak hour |

### `road_coverage`

`roughness_index`, `spike_index`, `jerk_magnitude`, `ride_comfort_score`, `speed_avg_kmh` (sample-weighted over
device-days), `passes` (device-days), `pothole_flags` (phone bump detector).

`bumpiness` = roughness / what the same drive typically reads at that speed (robust straight-line fit over
the drive's cells; 1 = usual), and `bumpiness_level`: normal (<= 1.3), bumpier (<= 1.8), very_bumpy. This is
what the dashboard shows. It says how bumpy the ride felt (joints and speed breakers count), not whether the
road is damaged: absolute roughness depends on the phone mount, vehicle, sample rate (1.5-250 Hz seen) and
speed, and checked against video it could not tell good roads from bad. `road_quality` (roughness <= 0.45
smooth, <= 0.80 fair, above rough) is kept for compatibility only.

## Rules

### Damage severity (0-100), per clip or photo

```
severity = min(objects x 10, 50)            # potholes + cracks + broken road visible at once
         + min(area_% x 3, 30)              # average % of the picture covered
         + frequency_% / 100 x 20           # share of frames with damage
```

A cell's severity is the mean over its visits. 6 potholes covering 14 % of the picture in 95 % of frames
scores 99 (severe); one small pothole seen briefly scores about 12 (good).

### Traffic level

From the vehicles the camera sees, not the recording car's speed (it slows for turns, signals and bad roads
on empty streets too). density = average vehicles visible per frame, peak = most in one frame:

- high: density >= 6, or peak >= 10, or density >= 4 while the recording car is under 15 km/h
- medium: density >= 3, or peak >= 5, or a slow queue (density >= 2, peak >= 4, under 30 km/h)
- low: everything else (1-2 cars ahead is light traffic)

The same rule labels a single clip and a merged cell. Known model limits: parked cars close to the camera
are counted, and the vehicle model often calls a white sedan "Bus".

### Damage detections that are dropped before counting

Checked on hand-labelled AI Patrol clips (`filter_damage_boxes` in `src/models/detection_model.py`):
boxes ending above 45 % of the frame height (sky, signboards), tall (> 12 %) and wide (> 15 %) boxes on the
bottom edge (dashboard and its windscreen reflection), and cracks under 0.50 confidence (texture, shadows,
lane paint).

### Ride metrics (sensor window or hexagon)

| Metric | Unit | Meaning |
|---|---|---|
| `roughness_index` | m/s^2 | RMS of the change in acceleration magnitude between 100 ms samples |
| `spike_index` | 0-1 | share of samples more than 2 standard deviations above the mean |
| `jerk_magnitude` | m/s^2 per sample | mean absolute change in acceleration magnitude |
| `vertical_displacement` | m | double-integrated vertical acceleration; drifts, **not used** in comfort |
| `ride_comfort_score` | 0-100 | `100 x (1 - 0.7 min(roughness/2, 1) - 0.15 min(spike/0.1, 1) - 0.15 min(jerk/1.5, 1))` |

Smooth roads score about 75-90, fair about 60-75, rough below about 65.

### Merging visits into a cell

Averages are plain running means over `event_count` visits; counts are added; the last 5 video links are kept.
Labels are recomputed from the merged values with the rules above.

### Re-scoring stored rows

After a scoring-rule change run `python tools/rescore_hex_tables.py` (dry run) and `--apply` (backs up first).
After a detector change, redo everything from the uploads: `tools/rebuild_from_uploads.py` (offline, writes a
local copy of all tables) then `tools/apply_rebuild.py` (compare; `--apply` backs up, then writes).

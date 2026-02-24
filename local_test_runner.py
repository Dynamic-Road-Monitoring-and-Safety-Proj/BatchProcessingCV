#!/usr/bin/env python3
"""
LOCAL TEST RUNNER — Offline pipeline test with SQLite + interactive map.

Usage:
    python local_test_runner.py --video-dir <path> --csv <path> [options]

Examples:
    python local_test_runner.py --video-dir ./2026-02-23 --csv ./2026-02-23.csv
    python local_test_runner.py --video-dir D:/data/vids --csv D:/data/sensor.csv --device cam_01
    python local_test_runner.py --video-dir ./vids --csv ./data.csv --dry-run
    python local_test_runner.py --video-dir ./vids --csv ./data.csv --fresh-db --no-map

Outputs (all in same directory as script unless overridden):
    local_results.db        — SQLite database (7 tables)
    results_map.html        — Interactive folium map (open in browser / Live Server)
    run_YYYYMMDD_HHMMSS.log — Full timestamped run log
    results_summary.json    — Machine-readable per-video + aggregate summary

Flags:
    --dry-run   Validate CSV + video discovery only, no YOLO inference
    --fresh-db  Delete existing DB before starting (clean re-runs)
    --no-map    Skip map generation (faster for large batches)
"""

import argparse
import json
import logging
import os
import sqlite3
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# ─── project root on sys.path ────────────────────────────────────────────
_project_root = str(Path(__file__).parent.resolve())
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from src.config.processing_config import ProcessingConfig
from src.processing.sensor_analyzer import SensorAnalyzer
from src.processing.video_processor import VideoProcessor
from src.processing.event_merger import EventMerger
from src.processing.metrics_calculator import MetricsCalculator
from src.models.detection_model import DetectionModel
from src.processing.video_annotator import VideoAnnotator

try:
    from src.processing.location_utils import LocationUtils
    H3_AVAILABLE = True
except Exception:
    H3_AVAILABLE = False

try:
    import folium
    FOLIUM_AVAILABLE = True
except ImportError:
    FOLIUM_AVAILABLE = False


# ═══════════════════════════════════════════════════════════════════════════
# Logging setup  (console + file, same format)
# ═══════════════════════════════════════════════════════════════════════════

def setup_logging(log_path: str) -> logging.Logger:
    logger = logging.getLogger("local_runner")
    logger.setLevel(logging.DEBUG)
    fmt = logging.Formatter("%(asctime)s  %(levelname)-7s  %(message)s", "%H:%M:%S")

    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.DEBUG)
    ch.setFormatter(fmt)

    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)

    logger.addHandler(ch)
    logger.addHandler(fh)
    return logger


# ═══════════════════════════════════════════════════════════════════════════
# SQLite schema
# ═══════════════════════════════════════════════════════════════════════════

DB_SCHEMA = """
CREATE TABLE IF NOT EXISTS videos (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    video_name        TEXT NOT NULL,
    video_path        TEXT,
    device_id         TEXT,
    date_str          TEXT,
    lat               REAL DEFAULT 0.0,
    lon               REAL DEFAULT 0.0,
    hex_id_damage     TEXT DEFAULT '',
    hex_id_congestion TEXT DEFAULT '',
    total_frames      INTEGER DEFAULT 0,
    duration_sec      REAL DEFAULT 0.0,
    data_quality      TEXT DEFAULT '',
    processing_time_s REAL DEFAULT 0.0,
    processed_at      TEXT
);

CREATE TABLE IF NOT EXISTS damage_detections (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    video_id   INTEGER REFERENCES videos(id),
    frame_num  INTEGER,
    label      TEXT,
    confidence REAL,
    bbox_x1    REAL, bbox_y1 REAL, bbox_x2 REAL, bbox_y2 REAL,
    lat        REAL DEFAULT 0.0,
    lon        REAL DEFAULT 0.0
);

CREATE TABLE IF NOT EXISTS vehicle_detections (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    video_id   INTEGER REFERENCES videos(id),
    frame_num  INTEGER,
    class_name TEXT,
    count      INTEGER DEFAULT 0
);

CREATE TABLE IF NOT EXISTS sensor_metrics (
    id                    INTEGER PRIMARY KEY AUTOINCREMENT,
    video_id              INTEGER REFERENCES videos(id),
    acc_x_avg             REAL, acc_y_avg REAL, acc_z_avg REAL,
    gyro_x_avg            REAL, gyro_y_avg REAL, gyro_z_avg REAL,
    velocity_avg          REAL,
    roughness_index       REAL,
    spike_index           REAL,
    vertical_displacement REAL,
    jerk_magnitude        REAL,
    ride_comfort_score    REAL
);

CREATE TABLE IF NOT EXISTS pothole_events (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    video_id         INTEGER REFERENCES videos(id),
    event_id         TEXT,
    trigger_time     TEXT,
    lat              REAL DEFAULT 0.0,
    lon              REAL DEFAULT 0.0,
    severity         TEXT DEFAULT '',
    validation_score REAL DEFAULT 0.0,
    sensor_json      TEXT DEFAULT '{}',
    detection_json   TEXT DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS hex_damage (
    hex_id               TEXT PRIMARY KEY,
    lat                  REAL, lon REAL,
    road_damage_area_avg REAL DEFAULT 0.0,
    total_potholes       INTEGER DEFAULT 0,
    total_cracks         INTEGER DEFAULT 0,
    damage_severity      REAL DEFAULT 0.0,
    roughness_index      REAL DEFAULT 0.0,
    ride_comfort         REAL DEFAULT 50.0,
    video_count          INTEGER DEFAULT 0,
    video_names          TEXT DEFAULT '[]'
);

CREATE TABLE IF NOT EXISTS hex_congestion (
    hex_id            TEXT PRIMARY KEY,
    lat               REAL, lon REAL,
    velocity_avg      REAL DEFAULT 0.0,
    vehicle_count_avg REAL DEFAULT 0.0,
    congestion_level  TEXT DEFAULT '',
    light_pct         REAL DEFAULT 0.0,
    medium_pct        REAL DEFAULT 0.0,
    heavy_pct         REAL DEFAULT 0.0,
    vehicle_detail    TEXT DEFAULT '{}',
    video_count       INTEGER DEFAULT 0,
    video_names       TEXT DEFAULT '[]'
);
"""


def init_db(db_path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.executescript(DB_SCHEMA)
    conn.commit()
    return conn


# ═══════════════════════════════════════════════════════════════════════════
# Main pipeline
# ═══════════════════════════════════════════════════════════════════════════

def run_pipeline(
    video_dir: str,
    csv_path: str,
    device_id: str = "local_device",
    date_str: str = "",
    db_path: str = "local_results.db",
    map_path: str = "results_map.html",
    log_path: str = "",
    summary_path: str = "results_summary.json",
    dry_run: bool = False,
    fresh_db: bool = False,
    no_map: bool = False,
    no_annotate: bool = False,
):
    if not date_str:
        date_str = datetime.now().strftime("%d-%m-%Y")
    if not log_path:
        log_path = f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"

    log = setup_logging(log_path)
    run_start = time.time()

    log.info("=" * 60)
    log.info("  LOCAL TEST RUNNER  —  BatchProcessingCV")
    log.info("=" * 60)
    log.info(f"Video dir  : {video_dir}")
    log.info(f"CSV        : {csv_path}")
    log.info(f"Device     : {device_id}")
    log.info(f"Database   : {db_path}")
    log.info(f"Map        : {map_path}")
    log.info(f"Log        : {log_path}")
    log.info(f"Summary    : {summary_path}")
    log.info(f"Mode       : {'DRY RUN' if dry_run else 'FULL INFERENCE'}")
    log.info(f"Annotated  : {'disabled (--no-annotate)' if no_annotate else 'enabled → <video>_annotated.mp4'}")

    # ── Config ──────────────────────────────────────────────────────
    config = ProcessingConfig.from_environment()
    weights_dir = Path(_project_root) / "weights"
    if not config.vehicle_model_path or not Path(config.vehicle_model_path).exists():
        config.vehicle_model_path = str(weights_dir / "best_Congestion.pt")
    if not config.damage_model_path or not Path(config.damage_model_path).exists():
        config.damage_model_path = str(weights_dir / "best_Pothole.pt")

    # ── Components ───────────────────────────────────────────────────
    log.info("\n[1/6] Initialising components…")
    sensor_analyzer = SensorAnalyzer(config)
    video_processor = VideoProcessor(config)
    event_merger = EventMerger(event_window_seconds=2.5)
    metrics_calculator = MetricsCalculator(config)
    detection_model = None
    video_annotator = None

    loc_utils = None
    if H3_AVAILABLE:
        try:
            loc_utils = LocationUtils(config)
            log.info("       H3 hexagonal tiling   : OK")
        except Exception as e:
            log.warning(f"       H3 unavailable: {e}")

    if not FOLIUM_AVAILABLE:
        log.warning("       folium not installed — map will be skipped (pip install folium)")

    # ── YOLO models ─────────────────────────────────────────────────
    if not dry_run:
        log.info("\n[2/6] Loading YOLO models…")
        detection_model = DetectionModel(config)

        vmodel_ok = Path(config.vehicle_model_path).exists()
        dmodel_ok = Path(config.damage_model_path).exists()

        if vmodel_ok:
            detection_model.load_vehicle_detection_model(config.vehicle_model_path)
            log.info(f"       Vehicle model : {Path(config.vehicle_model_path).name}  OK")
        else:
            log.error(f"       Vehicle model NOT FOUND: {config.vehicle_model_path}")

        if dmodel_ok:
            detection_model.load_damage_detection_model(config.damage_model_path)
            log.info(f"       Damage  model : {Path(config.damage_model_path).name}  OK")
        else:
            log.error(f"       Damage  model NOT FOUND: {config.damage_model_path}")

        try:
            import torch
            if torch.cuda.is_available():
                log.info(f"       Inference     : GPU  ({torch.cuda.get_device_name(0)})")
                log.info(f"       VRAM          : {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
            else:
                log.info("       Inference     : CPU  (no CUDA)")
        except Exception:
            pass

        # VideoAnnotator for drawing bounding boxes on output video
        annotator_settings = {
            "draw_vehicle_boxes": True,
            "draw_damage_boxes": True,
            "vehicle_box_color": [0, 255, 0],
            "damage_box_color": [0, 0, 255],
            "box_thickness": 2,
            "show_labels": True,
            "show_confidence": True,
            "font_scale": 0.5,
        }
        video_annotator = None if no_annotate else VideoAnnotator(annotator_settings)
    else:
        log.info("\n[2/6] Skipping YOLO load (dry-run mode)")

    # ── Sensor CSV ───────────────────────────────────────────────────
    log.info(f"\n[3/6] Analysing sensor CSV: {Path(csv_path).name}")
    csv_metrics = sensor_analyzer.analyze_sensor_data(csv_path)
    csv_df = sensor_analyzer.load_csv(csv_path)

    log.info(f"       Rows            : {csv_metrics['sample_count']}")
    log.info(f"       Data quality    : {csv_metrics['data_quality']}")
    loc_info = csv_metrics.get("location", {})
    log.info(f"       GPS (median)    : ({loc_info.get('lat', 0):.6f}, {loc_info.get('lon', 0):.6f})")
    dm = csv_metrics.get("derived_metrics", {})
    log.info(f"       Roughness index : {dm.get('roughness_index', 0):.4f}")
    log.info(f"       Ride comfort    : {dm.get('ride_comfort_score', 50):.1f}/100")
    log.info(f"       Velocity avg    : {csv_metrics.get('velocity_avg', 0):.1f} km/h")
    if csv_metrics.get("dropped_rows", 0):
        log.warning(f"       Dropped rows    : {csv_metrics['dropped_rows']} (NaN/invalid)")

    if csv_df is not None and not csv_df.empty and 'timestamp' in csv_df.columns:
        valid_ts = csv_df['timestamp'].dropna()
        if not valid_ts.empty:
            log.info(f"       CSV time range  : {valid_ts.min()} → {valid_ts.max()}")

    if dry_run and (csv_df is None or csv_df.empty):
        log.error("CSV parse failed — aborting dry-run")
        return

    # ── Discover videos ──────────────────────────────────────────────
    video_dir_path = Path(video_dir)
    videos = sorted(
        [f for f in video_dir_path.glob("*.mp4")
         if "_annotated" not in f.name and not f.name.startswith(".")],
        key=lambda f: f.name,
    )

    log.info(f"\n[4/6] Video discovery: {video_dir}")
    log.info(f"       Found {len(videos)} video(s)")
    total_size_mb = sum(f.stat().st_size for f in videos) / 1e6
    log.info(f"       Total size      : {total_size_mb:.1f} MB")

    for i, v in enumerate(videos, 1):
        sz = v.stat().st_size / 1e6
        ts = event_merger.extract_video_timestamp(v.name)
        log.debug(f"         [{i:02d}] {v.name}  ({sz:.1f} MB)  ts={ts}")

    if not videos:
        log.error(f"No .mp4 files found in {video_dir} — aborting")
        return

    if dry_run:
        log.info("\nDRY RUN complete — no inference performed.  Exiting.")
        return

    # ── DB init ──────────────────────────────────────────────────────
    if fresh_db and Path(db_path).exists():
        os.remove(db_path)
        log.info(f"       Deleted old DB: {db_path}  (--fresh-db)")
    conn = init_db(db_path)

    # ── Process videos ───────────────────────────────────────────────
    log.info(f"\n[5/6] Processing {len(videos)} video(s)…")
    log.info("-" * 60)

    all_results: List[Dict[str, Any]] = []
    failed_videos: List[str] = []

    for vi, vpath in enumerate(videos, 1):
        vname = vpath.name
        t0 = time.time()
        log.info(f"\n  [{vi:02d}/{len(videos):02d}]  {vname}")

        try:
            result = _process_one_video(
                vpath, vname, csv_metrics, csv_df,
                config, detection_model, video_processor,
                event_merger, loc_utils, sensor_analyzer, log,
                annotator=video_annotator,
                save_annotated=(not no_annotate),
            )
        except Exception as exc:
            log.error(f"         FAILED — {exc}")
            log.debug(f"         Traceback:\n{traceback.format_exc()}")
            failed_videos.append(vname)
            continue

        if result is None:
            failed_videos.append(vname)
            continue

        result["device_id"] = device_id
        result["date"] = date_str
        elapsed = time.time() - t0
        result["processing_time_s"] = round(elapsed, 2)

        agg = result.get("aggregated_metrics", {})
        loc = result["location"]
        dmg_c = agg.get("road_damage_counts", {})
        veh_c = agg.get("total_detections", {})

        log.info(f"         GPS            : ({loc['lat']:.5f}, {loc['lon']:.5f})")
        log.info(f"         Frames         : {agg.get('frames_processed', 0)}")
        log.info(f"         Vehicles       : {agg.get('total_vehicle_count', 0)}"
                 f"  (peak/frame: {agg.get('peak_vehicle_count', 0)})")
        if veh_c:
            by_cls = "  ".join(f"{k}:{v}" for k, v in sorted(veh_c.items()) if v > 0)
            if by_cls:
                log.info(f"           by class   : {by_cls}")
        log.info(f"         Damage total   : {agg.get('total_damage_count', 0)}"
                 f"  (potholes:{dmg_c.get('potholes', 0)}"
                 f"  cracks:{dmg_c.get('road_cracks', 0)}"
                 f"  barricades:{dmg_c.get('barricades', 0)}"
                 f"  bad_road:{dmg_c.get('bad_road', 0)})")
        log.info(f"         Damage area    : {agg.get('road_damage_area_avg', 0):.4f}"
                 f"  severity:{agg.get('damage_severity_score', 0):.1f}")
        log.info(f"         Damage freq    : {agg.get('damage_frequency', 0):.1f}% of frames")
        log.info(f"         Events merged  : {len(result.get('pothole_events', []))}")
        log.info(f"         Hex (damage)   : {loc.get('hex_id_damage', 'n/a')}")
        log.info(f"         Hex (congst.)  : {loc.get('hex_id_congestion', 'n/a')}")
        ann_path = result.get("annotated_video_path", "")
        if ann_path:
            log.info(f"         Annotated      : {ann_path}")
        else:
            log.info(f"         Annotated      : skipped (no detections or --no-annotate)")
        log.info(f"         Elapsed        : {elapsed:.1f}s")

        all_results.append(result)
        _store_result(conn, result, config, metrics_calculator, log)

    conn.close()

    # ── Final summary ────────────────────────────────────────────────
    run_elapsed = time.time() - run_start
    log.info("\n" + "=" * 60)
    log.info("  PIPELINE COMPLETE")
    log.info("=" * 60)
    log.info(f"  Processed  : {len(all_results)} / {len(videos)} videos")
    if failed_videos:
        log.warning(f"  Failed     : {len(failed_videos)}  →  {failed_videos}")

    total_potholes = sum(
        r["aggregated_metrics"].get("road_damage_counts", {}).get("potholes", 0)
        for r in all_results
    )
    total_cracks = sum(
        r["aggregated_metrics"].get("road_damage_counts", {}).get("road_cracks", 0)
        for r in all_results
    )
    total_vehicles = sum(r["aggregated_metrics"].get("total_vehicle_count", 0) for r in all_results)
    total_frames = sum(r["aggregated_metrics"].get("frames_processed", 0) for r in all_results)
    total_events = sum(len(r.get("pothole_events", [])) for r in all_results)

    log.info(f"  Total frames    : {total_frames}")
    log.info(f"  Total vehicles  : {total_vehicles}")
    log.info(f"  Total potholes  : {total_potholes}")
    log.info(f"  Total cracks    : {total_cracks}")
    log.info(f"  Total events    : {total_events}")
    log.info(f"  Wall time       : {run_elapsed:.1f}s  ({run_elapsed/60:.1f} min)")
    db_kb = os.path.getsize(db_path) / 1024 if Path(db_path).exists() else 0
    log.info(f"  Database        : {db_path}  ({db_kb:.0f} KB)")

    # ── JSON summary ─────────────────────────────────────────────────
    summary = {
        "run_timestamp": datetime.utcnow().isoformat(),
        "device_id": device_id,
        "date": date_str,
        "video_dir": str(video_dir),
        "csv_path": csv_path,
        "total_videos_found": len(videos),
        "total_videos_processed": len(all_results),
        "failed_videos": failed_videos,
        "wall_time_s": round(run_elapsed, 2),
        "aggregate": {
            "total_frames": total_frames,
            "total_vehicles": total_vehicles,
            "total_potholes": total_potholes,
            "total_cracks": total_cracks,
            "total_pothole_events": total_events,
        },
        "sensor_csv": {
            "rows": csv_metrics.get("sample_count", 0),
            "data_quality": csv_metrics.get("data_quality", ""),
            "velocity_avg_kmh": csv_metrics.get("velocity_avg", 0),
            "roughness_index": dm.get("roughness_index", 0),
            "ride_comfort": dm.get("ride_comfort_score", 50),
            "gps_median": loc_info,
        },
        "per_video": [
            {
                "video_name": r["video_name"],
                "lat": r["location"]["lat"],
                "lon": r["location"]["lon"],
                "hex_damage": r["location"].get("hex_id_damage", ""),
                "hex_congestion": r["location"].get("hex_id_congestion", ""),
                "frames": r["aggregated_metrics"].get("frames_processed", 0),
                "vehicles": r["aggregated_metrics"].get("total_vehicle_count", 0),
                "vehicle_classes": r["aggregated_metrics"].get("total_detections", {}),
                "damage": r["aggregated_metrics"].get("road_damage_counts", {}),
                "damage_severity": r["aggregated_metrics"].get("damage_severity_score", 0),
                "damage_frequency_pct": r["aggregated_metrics"].get("damage_frequency", 0),
                "pothole_events": len(r.get("pothole_events", [])),
                "processing_time_s": r.get("processing_time_s", 0),
            }
            for r in all_results
        ],
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)
    log.info(f"  Summary JSON    : {summary_path}")

    # ── Map ──────────────────────────────────────────────────────────
    if not no_map:
        log.info(f"\n[6/6] Generating map → {map_path}")
        _generate_map(db_path, map_path, log)
        if Path(map_path).exists():
            log.info(f"  Map             : {map_path}  ({os.path.getsize(map_path)/1024:.0f} KB)")
    else:
        log.info("\n[6/6] Map generation skipped (--no-map)")

    log.info(f"  Log file        : {log_path}")
    log.info("\n  Open results_map.html → right-click in VS Code → 'Open in Default Browser'")
    log.info("  Or: install 'Live Server' extension, click 'Go Live'\n")


# ═══════════════════════════════════════════════════════════════════════════
# Per-video processing
# ═══════════════════════════════════════════════════════════════════════════

def _process_one_video(
    vpath: Path,
    vname: str,
    csv_metrics: Dict,
    csv_df: Optional[pd.DataFrame],
    config: ProcessingConfig,
    detection_model,
    video_processor: VideoProcessor,
    event_merger: EventMerger,
    loc_utils,
    sensor_analyzer: SensorAnalyzer,
    log: logging.Logger,
    annotator: Optional["VideoAnnotator"] = None,
    save_annotated: bool = True,
) -> Optional[Dict[str, Any]]:
    detection_model.reset_trackers()

    meta = video_processor.get_video_metadata(str(vpath))
    frame_area = meta.get("width", 0) * meta.get("height", 0)
    log.debug(f"         Video meta : {meta.get('width')}x{meta.get('height')}"
              f"  fps={meta.get('fps', '?')}  total={meta.get('total_frames', '?')}")

    if frame_area == 0:
        for _, frame in video_processor.extract_frames_streaming(str(vpath), fps=4):
            frame_area = video_processor.calculate_frame_area(frame)
            break

    if frame_area == 0:
        log.warning("         frame_area=0 — cannot compute coverage — skipping")
        return None

    # GPS from timestamp
    video_ts = event_merger.extract_video_timestamp(vname)
    lat = csv_metrics["location"]["lat"]
    lon = csv_metrics["location"]["lon"]
    gps_source = "csv_median"

    if video_ts and csv_df is not None and not csv_df.empty:
        vlat, vlon = sensor_analyzer.get_location_at_timestamp(csv_df, video_ts, tolerance_seconds=30.0)
        if vlat != 0.0 or vlon != 0.0:
            lat, lon = vlat, vlon
            gps_source = f"ts_match({video_ts})"
    log.debug(f"         GPS source : {gps_source}")

    # Inference loop
    vehicle_frame_results = []
    pothole_frame_results = []
    all_frames = []  # retained for annotated video output
    batch_size = getattr(config, "batch_size", 8)
    total_frames = 0

    for frame_batch in video_processor.extract_frames_batched(str(vpath), fps=4, batch_size=batch_size):
        frames = [f for _, f in frame_batch]
        v_batch, d_batch = detection_model.detect_batch_parallel(frames, frame_area, use_tracking=True)

        for i, (fn, _frame) in enumerate(frame_batch):
            vdet = v_batch[i] if i < len(v_batch) else {}
            ddet = d_batch[i] if i < len(d_batch) else {}
            vehicle_frame_results.append({
                "frame_num": fn,
                "vehicle_detections": vdet,
                "damage_detections": ddet,
            })
            if save_annotated and annotator:
                all_frames.append((fn, _frame))
            # Trigger on any damage (potholes OR cracks OR bad_road)
            if any(ddet.get(k, 0) > 0 for k in ("potholes", "road_cracks", "bad_road")):
                pothole_frame_results.append({
                    "frame_number": fn,
                    "bboxes": ddet.get("bboxes", []),
                    "confidences": ddet.get("confidences", []),
                })
        total_frames += len(frame_batch)

    if total_frames == 0:
        log.warning("         Zero frames extracted — skipping")
        return None

    # Write annotated video (bounding boxes drawn on sampled frames)
    annotated_path = ""
    if save_annotated and annotator and all_frames:
        ann_out = vpath.parent / (vpath.stem + "_annotated.mp4")
        try:
            annotated_path = annotator.create_annotated_video(
                frames=all_frames,
                frame_results=vehicle_frame_results,
                output_path=str(ann_out),
                fps=4.0,
            ) or ""
        except Exception as e:
            log.debug(f"         Annotator: {e}")
    del all_frames  # free frame memory

    # Aggregated metrics
    agg = _aggregate_metrics(vehicle_frame_results)

    # Event merging — build csv path sibling to video parent dir
    merged_events = []
    try:
        # CSV is named same as the date folder (parent of vpath)
        inferred_csv = vpath.parent.parent / (vpath.parent.name + ".csv")
        if not inferred_csv.exists():
            # Try direct parent
            inferred_csv = list(vpath.parent.parent.glob("*.csv"))
            inferred_csv = inferred_csv[0] if inferred_csv else None
        if inferred_csv:
            merged_events = event_merger.merge_events(
                csv_path=str(inferred_csv),
                video_filename=vname,
                pothole_detections=pothole_frame_results,
                fps=4.0,
                total_frames=total_frames,
            )
    except Exception as e:
        log.debug(f"         event_merger: {e}")

    # ── Per-video sensor metrics (time-windowed, not whole-CSV) ──────
    duration_s = round(total_frames / 4.0, 2)
    per_video_sensor = csv_metrics  # fallback
    if video_ts and csv_df is not None and not csv_df.empty:
        try:
            pv = sensor_analyzer.analyze_sensor_data_for_window(
                csv_df, video_ts, duration_s, buffer_seconds=2.0,
            )
            if pv.get("sample_count", 0) > 0:
                per_video_sensor = pv
                log.debug(f"         Per-video sensor : {pv['sample_count']} rows, "
                          f"roughness={pv['derived_metrics']['roughness_index']:.4f}, "
                          f"comfort={pv['derived_metrics']['ride_comfort_score']:.1f}")
        except Exception as e:
            log.debug(f"         per-video sensor fallback: {e}")

    # H3 hex IDs
    hex_damage = hex_cong = ""
    if loc_utils and (lat != 0.0 or lon != 0.0):
        try:
            hex_damage = loc_utils.lat_lon_to_h3(lat, lon, resolution=config.h3_resolution_damage)
            hex_cong = loc_utils.lat_lon_to_h3(lat, lon, resolution=config.h3_resolution_congestion)
        except Exception as e:
            log.debug(f"         H3: {e}")

    return {
        "video_name": vname,
        "video_path": str(vpath),
        "annotated_video_path": annotated_path,
        "location": {"lat": lat, "lon": lon, "hex_id_damage": hex_damage, "hex_id_congestion": hex_cong},
        "video_metadata": {
            "total_frames": total_frames,
            "duration_seconds": duration_s,
            "fps": 4.0,
        },
        "aggregated_metrics": agg,
        "sensor_data": per_video_sensor,
        "pothole_events": merged_events,
        "vehicle_frame_results": vehicle_frame_results,
    }


# ═══════════════════════════════════════════════════════════════════════════
# Metric aggregation
# ═══════════════════════════════════════════════════════════════════════════

def _aggregate_metrics(frame_results: List[Dict]) -> Dict[str, Any]:
    """Aggregate per-frame results.

    Damage counts = peak (max) visible in any single frame, which avoids
    double-counting the same pothole appearing across many frames.
    """
    if not frame_results:
        return {}

    _DMG_KEYS = ("potholes", "road_cracks", "barricades", "bad_road")

    total_vc: Dict[str, int] = {}
    total_coverage: List[float] = []
    damage_areas: List[float] = []
    peak_dmg: Dict[str, int] = {k: 0 for k in _DMG_KEYS}

    for frame in frame_results:
        vdet = frame.get("vehicle_detections", {})
        for k, v in vdet.items():
            if not k.endswith("_coverage") and k != "total_vehicle_count":
                if isinstance(v, (int, float)) and v == v:
                    total_vc[k] = total_vc.get(k, 0) + int(v)
        cov = vdet.get("total_vehicle_coverage")
        if cov is not None and isinstance(cov, (int, float)) and cov == cov:
            total_coverage.append(float(cov))

        ddet = frame.get("damage_detections", {})
        for k in _DMG_KEYS:
            val = ddet.get(k, 0)
            if isinstance(val, (int, float)) and val == val:
                peak_dmg[k] = max(peak_dmg[k], int(val))

        area = ddet.get("total_damage_area", 0)
        if isinstance(area, (int, float)) and area == area and area > 0:
            damage_areas.append(float(area))

    n = len(frame_results)
    total_v = sum(total_vc.values())
    total_d = sum(peak_dmg.values())
    avg_dmg_area = sum(damage_areas) / len(damage_areas) if damage_areas else 0.0
    dmg_density = total_d / n if n else 0
    dmg_severity = min(100.0, (avg_dmg_area * 1000) + (dmg_density * 10))

    peak_veh = 0
    for frame in frame_results:
        c = sum(
            int(v) for k, v in frame.get("vehicle_detections", {}).items()
            if not k.endswith("_coverage") and k != "total_vehicle_count"
            and isinstance(v, (int, float)) and v == v
        )
        peak_veh = max(peak_veh, c)

    frames_with_dmg = sum(1 for a in damage_areas if a > 0)
    return {
        "total_detections": total_vc,
        "total_vehicle_count": total_v,
        "total_vehicle_count_avg": round(total_v / n, 3) if n else 0,
        "peak_vehicle_count": peak_veh,
        "traffic_density": round(total_v / n, 3) if n else 0,
        "vehicle_coverage_avg": round(sum(total_coverage) / len(total_coverage), 5) if total_coverage else 0,
        "road_damage_counts": dict(peak_dmg),
        "total_damage_count": total_d,
        "road_damage_area_avg": round(avg_dmg_area, 6),
        "damage_severity_score": round(dmg_severity, 2),
        "frames_processed": n,
        "frames_with_damage": frames_with_dmg,
        "damage_frequency": round(frames_with_dmg / n * 100, 2) if n else 0,
    }


# ═══════════════════════════════════════════════════════════════════════════
# SQLite persistence
# ═══════════════════════════════════════════════════════════════════════════

def _store_result(
    conn: sqlite3.Connection,
    result: Dict,
    config: ProcessingConfig,
    mcalc: MetricsCalculator,
    log: logging.Logger,
):
    cur = conn.cursor()
    loc = result["location"]
    meta = result["video_metadata"]
    sensor = result["sensor_data"]
    agg = result.get("aggregated_metrics", {})
    dm = sensor.get("derived_metrics", {})

    # videos
    cur.execute(
        """INSERT INTO videos
           (video_name, video_path, device_id, date_str, lat, lon,
            hex_id_damage, hex_id_congestion, total_frames, duration_sec,
            data_quality, processing_time_s, processed_at)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            result["video_name"], result.get("video_path", ""), result.get("device_id", ""),
            result.get("date", ""),
            loc["lat"], loc["lon"],
            loc.get("hex_id_damage", ""), loc.get("hex_id_congestion", ""),
            meta["total_frames"], meta["duration_seconds"],
            sensor.get("data_quality", ""),
            result.get("processing_time_s", 0),
            datetime.utcnow().isoformat(),
        ),
    )
    video_id = cur.lastrowid

    # sensor_metrics
    sa = sensor.get("sensor_averages", {})
    cur.execute(
        """INSERT INTO sensor_metrics
           (video_id, acc_x_avg, acc_y_avg, acc_z_avg,
            gyro_x_avg, gyro_y_avg, gyro_z_avg, velocity_avg,
            roughness_index, spike_index, vertical_displacement,
            jerk_magnitude, ride_comfort_score)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            video_id,
            sa.get("acc_x_avg", 0), sa.get("acc_y_avg", 0), sa.get("acc_z_avg", 0),
            sa.get("gyro_x_avg", 0), sa.get("gyro_y_avg", 0), sa.get("gyro_z_avg", 0),
            sensor.get("velocity_avg", 0),
            dm.get("roughness_index", 0), dm.get("spike_index", 0),
            dm.get("vertical_displacement", 0), dm.get("jerk_magnitude", 0),
            dm.get("ride_comfort_score", 50),
        ),
    )

    # damage_detections (per bbox)
    for fr in result.get("vehicle_frame_results", []):
        ddet = fr.get("damage_detections", {})
        bboxes = ddet.get("bboxes", [])
        confs = ddet.get("confidences", [])
        labels = ddet.get("labels", [])
        for j, bbox in enumerate(bboxes):
            cur.execute(
                """INSERT INTO damage_detections
                   (video_id, frame_num, label, confidence,
                    bbox_x1, bbox_y1, bbox_x2, bbox_y2, lat, lon)
                   VALUES (?,?,?,?,?,?,?,?,?,?)""",
                (
                    video_id, fr["frame_num"],
                    labels[j] if j < len(labels) else "damage",
                    float(confs[j]) if j < len(confs) else 0.0,
                    float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]),
                    loc["lat"], loc["lon"],
                ),
            )

    # vehicle_detections (per frame per class, non-zero only)
    for fr in result.get("vehicle_frame_results", []):
        for cls_name, cnt in fr.get("vehicle_detections", {}).items():
            if cls_name.endswith("_coverage") or cls_name.startswith("total_"):
                continue
            if isinstance(cnt, (int, float)) and cnt > 0:
                cur.execute(
                    "INSERT INTO vehicle_detections (video_id, frame_num, class_name, count) VALUES (?,?,?,?)",
                    (video_id, fr["frame_num"], cls_name, int(cnt)),
                )

    # pothole_events
    for ev in result.get("pothole_events", []):
        ev_loc = ev.get("location", {})
        cur.execute(
            """INSERT INTO pothole_events
               (video_id, event_id, trigger_time, lat, lon,
                severity, validation_score, sensor_json, detection_json)
               VALUES (?,?,?,?,?,?,?,?,?)""",
            (
                video_id, ev.get("event_id", ""), ev.get("trigger_time", ""),
                float(ev_loc.get("lat", loc["lat"])),
                float(ev_loc.get("lon", loc["lon"])),
                ev.get("dashboard_metrics", {}).get("severity", ""),
                float(ev.get("dashboard_metrics", {}).get("validation_score", 0)),
                json.dumps(ev.get("sensor_metrics", {}), default=str),
                json.dumps(ev.get("detection_metrics", {}), default=str),
            ),
        )

    # hex_damage (upsert, accumulate)
    hex_d = loc.get("hex_id_damage", "")
    if hex_d:
        existing = cur.execute("SELECT * FROM hex_damage WHERE hex_id=?", (hex_d,)).fetchone()
        prev_vnames = json.loads(existing["video_names"]) if existing else []
        prev_vnames.append(result["video_name"])
        vcount = (existing["video_count"] if existing else 0) + 1
        prev_area = existing["road_damage_area_avg"] if existing else 0
        new_area = ((prev_area * (vcount - 1)) + agg.get("road_damage_area_avg", 0)) / vcount
        cur.execute(
            """INSERT OR REPLACE INTO hex_damage
               (hex_id, lat, lon, road_damage_area_avg, total_potholes, total_cracks,
                damage_severity, roughness_index, ride_comfort, video_count, video_names)
               VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
            (
                hex_d, loc["lat"], loc["lon"],
                round(new_area, 6),
                (existing["total_potholes"] if existing else 0)
                + agg.get("road_damage_counts", {}).get("potholes", 0),
                (existing["total_cracks"] if existing else 0)
                + agg.get("road_damage_counts", {}).get("road_cracks", 0),
                agg.get("damage_severity_score", 0),
                dm.get("roughness_index", 0),
                dm.get("ride_comfort_score", 50),
                vcount,
                json.dumps(prev_vnames[-10:]),
            ),
        )

    # hex_congestion (upsert)
    hex_c = loc.get("hex_id_congestion", "")
    if hex_c:
        existing = cur.execute("SELECT * FROM hex_congestion WHERE hex_id=?", (hex_c,)).fetchone()
        prev_vnames = json.loads(existing["video_names"]) if existing else []
        prev_vnames.append(result["video_name"])
        vcount = (existing["video_count"] if existing else 0) + 1
        vel_avg = sensor.get("velocity_avg", 0)
        comp = mcalc.classify_vehicle_composition(agg.get("total_detections", {}))
        cong_level = mcalc.calculate_congestion_level(vel_avg)
        prev_vavg = existing["vehicle_count_avg"] if existing else 0
        new_vavg = ((prev_vavg * (vcount - 1)) + agg.get("total_vehicle_count_avg", 0)) / vcount
        cur.execute(
            """INSERT OR REPLACE INTO hex_congestion
               (hex_id, lat, lon, velocity_avg, vehicle_count_avg, congestion_level,
                light_pct, medium_pct, heavy_pct, vehicle_detail, video_count, video_names)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                hex_c, loc["lat"], loc["lon"],
                vel_avg, round(new_vavg, 3), cong_level,
                comp.get("light", 0), comp.get("medium", 0), comp.get("heavy", 0),
                json.dumps(comp.get("detailed", {}), default=str),
                vcount, json.dumps(prev_vnames[-10:]),
            ),
        )

    conn.commit()


# ═══════════════════════════════════════════════════════════════════════════
# Map generation
# ═══════════════════════════════════════════════════════════════════════════

_SEV_COLORS = {"High": "red", "Medium": "orange", "Low": "green", "": "blue"}
_CONG_COLORS = {"high": "red", "medium": "orange", "low": "green", "": "gray"}


def _generate_map(db_path: str, map_path: str, log: logging.Logger):
    if not FOLIUM_AVAILABLE:
        log.warning("folium not installed — skipping map")
        return

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row

    rows = conn.execute("SELECT lat, lon FROM videos WHERE (lat != 0 OR lon != 0)").fetchall()
    if not rows:
        log.warning("       No GPS data — map centred on India")
        center, zoom = [20.5937, 78.9629], 5
    else:
        lats = [r["lat"] for r in rows]
        lons = [r["lon"] for r in rows]
        center = [sum(lats) / len(lats), sum(lons) / len(lons)]
        zoom = 16

    m = folium.Map(location=center, zoom_start=zoom, tiles="OpenStreetMap")

    # ── Video markers ────────────────────────────────────────────────
    vg = folium.FeatureGroup(name="📹 Video Locations", show=True)
    for vr in conn.execute(
        "SELECT v.*, s.roughness_index, s.ride_comfort_score, s.velocity_avg "
        "FROM videos v LEFT JOIN sensor_metrics s ON s.video_id = v.id"
    ).fetchall():
        if vr["lat"] == 0 and vr["lon"] == 0:
            continue
        h = (
            f"<div style='font-family:monospace;font-size:12px;min-width:270px'>"
            f"<b>📹 {vr['video_name']}</b><hr style='margin:4px 0'>"
            f"<b>Device:</b> {vr['device_id']} &nbsp; <b>Date:</b> {vr['date_str']}<br>"
            f"<b>Frames:</b> {vr['total_frames']} ({vr['duration_sec']:.1f}s)"
            f"&nbsp; <b>Proc time:</b> {vr['processing_time_s'] or 0:.1f}s<br>"
            f"<b>GPS:</b> ({vr['lat']:.6f}, {vr['lon']:.6f})<br>"
            f"<b>Data quality:</b> {vr['data_quality']}<hr style='margin:4px 0'>"
            f"<b>Roughness:</b> {vr['roughness_index'] or 0:.4f}"
            f"&nbsp; <b>Comfort:</b> {vr['ride_comfort_score'] or 50:.1f}/100<br>"
            f"<b>Velocity:</b> {vr['velocity_avg'] or 0:.1f} km/h<br>"
            f"<b>Hex damage:</b> {vr['hex_id_damage']}<br>"
            f"<b>Hex congestion:</b> {vr['hex_id_congestion']}"
            f"</div>"
        )
        folium.Marker(
            [vr["lat"], vr["lon"]],
            popup=folium.Popup(h, max_width=380),
            tooltip=vr["video_name"],
            icon=folium.Icon(color="blue", icon="video-camera", prefix="fa"),
        ).add_to(vg)
    vg.add_to(m)

    # ── Pothole event circles (capped to keep map renderable) ────────
    _MAP_EVENT_LIMIT = 500
    all_pe = conn.execute(
        "SELECT pe.*, v.video_name FROM pothole_events pe JOIN videos v ON v.id = pe.video_id"
        " WHERE (pe.lat != 0 OR pe.lon != 0)"
        " ORDER BY pe.validation_score DESC"
        f" LIMIT {_MAP_EVENT_LIMIT}"
    ).fetchall()
    total_pe_count = conn.execute("SELECT COUNT(*) FROM pothole_events").fetchone()[0]
    layer_label = (
        f"🕳️ Pothole Events (top {_MAP_EVENT_LIMIT} of {total_pe_count})"
        if total_pe_count > _MAP_EVENT_LIMIT
        else f"🕳️ Pothole Events ({total_pe_count})"
    )
    pg = folium.FeatureGroup(name=layer_label, show=True)
    for pe in all_pe:
        plat, plon = pe["lat"] or 0, pe["lon"] or 0
        if plat == 0 and plon == 0:
            continue
        sev = pe["severity"] or ""
        c = _SEV_COLORS.get(sev, "purple")
        h = (
            f"<div style='font-family:monospace;font-size:12px;min-width:230px'>"
            f"<b>🕳️ Pothole Event</b><hr style='margin:4px 0'>"
            f"<b>Video:</b> {pe['video_name']}<br>"
            f"<b>Trigger:</b> {pe['trigger_time']}<br>"
            f"<b>Severity:</b> <span style='color:{c};font-weight:bold'>{sev or 'n/a'}</span><br>"
            f"<b>Validation:</b> {pe['validation_score']:.2f}<br>"
            f"<b>GPS:</b> ({plat:.6f}, {plon:.6f})"
            f"</div>"
        )
        folium.CircleMarker(
            [plat, plon], radius=10, color=c, fill=True,
            fill_color=c, fill_opacity=0.75,
            popup=folium.Popup(h, max_width=320),
            tooltip=f"Pothole ({sev or '?'})",
        ).add_to(pg)
    pg.add_to(m)

    # ── Damage hexagons ──────────────────────────────────────────────
    dg = folium.FeatureGroup(name="🔴 Damage Hexagons", show=True)
    for hd in conn.execute("SELECT * FROM hex_damage").fetchall():
        if hd["lat"] == 0 and hd["lon"] == 0:
            continue
        boundary = _get_hex_boundary(hd["hex_id"])
        sc = hd["damage_severity"] or 0
        fc = "red" if sc > 50 else ("orange" if sc > 20 else "green")
        h = (
            f"<div style='font-family:monospace;font-size:12px;min-width:250px'>"
            f"<b>🔴 Damage Hex</b>  <small>{hd['hex_id']}</small><hr style='margin:4px 0'>"
            f"<b>Potholes:</b> {hd['total_potholes']} &nbsp; <b>Cracks:</b> {hd['total_cracks']}<br>"
            f"<b>Damage area avg:</b> {hd['road_damage_area_avg']:.6f}<br>"
            f"<b>Severity:</b> <b style='color:{fc}'>{hd['damage_severity']:.1f}</b><br>"
            f"<b>Roughness:</b> {hd['roughness_index']:.4f}<br>"
            f"<b>Ride comfort:</b> {hd['ride_comfort']:.1f}/100<br>"
            f"<b>Videos ({hd['video_count']}):</b> {hd['video_names']}"
            f"</div>"
        )
        _add_hex_to_layer(
            dg, hd["lat"], hd["lon"], boundary, fc, h,
            f"Hex: {hd['total_potholes']} potholes | sev={hd['damage_severity']:.0f}"
        )
    dg.add_to(m)

    # ── Congestion hexagons ──────────────────────────────────────────
    cg = folium.FeatureGroup(name="🚗 Congestion Hexagons", show=False)
    for hc in conn.execute("SELECT * FROM hex_congestion").fetchall():
        if hc["lat"] == 0 and hc["lon"] == 0:
            continue
        boundary = _get_hex_boundary(hc["hex_id"])
        cong = hc["congestion_level"] or ""
        c = _CONG_COLORS.get(cong, "gray")
        h = (
            f"<div style='font-family:monospace;font-size:12px;min-width:250px'>"
            f"<b>🚗 Congestion Hex</b>  <small>{hc['hex_id']}</small><hr style='margin:4px 0'>"
            f"<b>Velocity:</b> {hc['velocity_avg']:.1f} km/h<br>"
            f"<b>Level:</b> <b style='color:{c}'>{cong or 'n/a'}</b><br>"
            f"<b>Vehicles/frame avg:</b> {hc['vehicle_count_avg']:.2f}<br>"
            f"<b>Light:</b> {hc['light_pct']:.1f}%"
            f"  <b>Med:</b> {hc['medium_pct']:.1f}%"
            f"  <b>Heavy:</b> {hc['heavy_pct']:.1f}%<br>"
            f"<b>Detail:</b> {hc['vehicle_detail']}<br>"
            f"<b>Videos ({hc['video_count']}):</b> {hc['video_names']}"
            f"</div>"
        )
        _add_hex_to_layer(cg, hc["lat"], hc["lon"], boundary, c, h, f"Congestion: {cong}")
    cg.add_to(m)

    folium.LayerControl(collapsed=False).add_to(m)

    # Legend
    m.get_root().html.add_child(folium.Element(
        "<div style='position:fixed;bottom:30px;left:10px;z-index:1000;background:white;"
        "padding:12px 16px;border-radius:8px;box-shadow:0 2px 8px rgba(0,0,0,.3);"
        "font-family:monospace;font-size:12px;line-height:1.9'>"
        "<b>Legend</b><br>"
        "<span style='color:blue'>📹</span> Video GPS location<br>"
        "<span style='color:red'>●</span> High severity pothole event<br>"
        "<span style='color:orange'>●</span> Medium severity<br>"
        "<span style='color:green'>●</span> Low severity / good road<br>"
        "<span style='color:red'>⬡</span> High damage hex (sev &gt; 50)<br>"
        "<span style='color:orange'>⬡</span> Medium damage hex<br>"
        "<span style='color:green'>⬡</span> Low / no damage hex<br>"
        "<span style='color:red'>⬡</span> High congestion (off by default)<br>"
        "</div>"
    ))
    m.save(map_path)
    conn.close()


def _get_hex_boundary(hex_id: str):
    if not H3_AVAILABLE or not hex_id:
        return None
    try:
        import h3
        return h3.cell_to_boundary(hex_id)
    except Exception:
        return None


def _add_hex_to_layer(layer, lat, lon, boundary, color, popup_html, tooltip):
    popup = folium.Popup(popup_html, max_width=380)
    if boundary:
        folium.Polygon(
            locations=[(la, lo) for la, lo in boundary],
            color=color, weight=2, fill=True,
            fill_color=color, fill_opacity=0.35,
            popup=popup, tooltip=tooltip,
        ).add_to(layer)
    else:
        folium.CircleMarker(
            [lat, lon], radius=16, color=color,
            fill=True, fill_color=color, fill_opacity=0.35,
            popup=popup, tooltip=tooltip,
        ).add_to(layer)


# ═══════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════

def main():
    p = argparse.ArgumentParser(
        description="Local test runner — YOLO + SQLite + folium map",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python local_test_runner.py --video-dir ./2026-02-23 --csv ./2026-02-23.csv
  python local_test_runner.py --video-dir ./vids --csv ./data.csv --dry-run
  python local_test_runner.py --video-dir ./vids --csv ./data.csv --fresh-db --device cam_01
        """,
    )
    p.add_argument("--video-dir", required=True, help="Folder containing .mp4 files")
    p.add_argument("--csv",       required=True, help="Sensor CSV file")
    p.add_argument("--device",    default="local_device",       help="Device ID label")
    p.add_argument("--date",      default="",                   help="Date dd-mm-yyyy (default: today)")
    p.add_argument("--db",        default="local_results.db",   help="SQLite path")
    p.add_argument("--map",       default="results_map.html",   help="HTML map path")
    p.add_argument("--summary",   default="results_summary.json", help="JSON summary path")
    p.add_argument("--dry-run",      action="store_true", help="Check CSV + videos only, skip YOLO")
    p.add_argument("--fresh-db",     action="store_true", help="Delete existing DB first")
    p.add_argument("--no-map",       action="store_true", help="Skip map generation")
    p.add_argument("--no-annotate",  action="store_true", help="Skip saving annotated output videos")
    args = p.parse_args()

    if not Path(args.video_dir).is_dir():
        print(f"Error: video directory not found: {args.video_dir}")
        sys.exit(1)
    if not Path(args.csv).is_file():
        print(f"Error: CSV file not found: {args.csv}")
        sys.exit(1)

    log_path = f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"

    run_pipeline(
        video_dir=args.video_dir,
        csv_path=args.csv,
        device_id=args.device,
        date_str=args.date,
        db_path=args.db,
        map_path=args.map,
        log_path=log_path,
        summary_path=args.summary,
        dry_run=args.dry_run,
        fresh_db=args.fresh_db,
        no_map=args.no_map,
        no_annotate=args.no_annotate,
    )


if __name__ == "__main__":
    main()

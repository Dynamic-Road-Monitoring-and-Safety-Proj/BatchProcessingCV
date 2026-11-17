"""
AI Patrol + capture-day sensor log processing, run as part of BatchProcessor.

Reads (never deletes, never overwrites):
    patrol/dt=D/device=ID/clips/*.mp4|json, patrol/dt=D/device=ID/detections/*.jpg|json
    csv/dt=D/device=ID/D.part-<offset>.csv
Writes:
    s3://<bucket>/processed/patrol/...         annotated, upright copies (H.264 clips, JPEG photos)
    road_{city}_damage / road_{city}_congestion  same hex tables and aggregation as the legacy videos
    road_processed_videos                      checkpoint rows + per-clip road reports (map pins)
    road_patrol_events                         one item per event (triggers, server check, sensor evidence)
    road_device_days                           one item per device-day (sensor-log stats, device health)
    road_coverage                              ride quality per H3 hexagon for every road driven

Work is found by listing S3 (not by date), so a day uploaded weeks late is still processed.
Each event / CSV day is checkpointed in road_processed_videos and skipped on later runs
unless its upload changed.
"""

import os
import shutil
import statistics
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path as _Path
from typing import Dict, Any, List, Optional, Tuple

import cv2
import h3

_project_root = str(_Path(__file__).parent.parent.resolve())
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from src.data.patrol_keys import group_objects, PatrolEventKeys, CsvDayKeys
from src.processing import sensor_day as sd
from src.processing import patrol_media as pm
from src.processing.same_pothole import detection, groups
from src.processing.patrol_sidecar import parse_sidecar, SidecarError
from src.processing.city_location_utils import CityLocationUtils
from src.processing.road_scores import damage_class, SEVERITY_MODERATE, SEVERITY_SEVERE
from src.utils.logger import setup_logger

# Own handler (module loggers from get_logger() have none and would print nothing below WARNING)
logger = setup_logger('patrol', log_file='/tmp/batch_processing.log')

ORPHAN_MEDIA_AFTER_S = 24 * 3600


def _iso(dt_obj: datetime) -> str:
    return dt_obj.astimezone(timezone.utc).isoformat()


def _unique_counts(events: List[Dict[str, Any]]) -> Dict[str, Any]:
    """One pothole saved as several clips / photos (same_pothole_as) counts once per class."""
    found: Dict[str, set] = {}
    for e in events:
        found.setdefault(e.get('same_pothole_as') or e['stem'], set()).update(e.get('phone_classes') or [])
    by_class = Counter(c for classes in found.values() for c in classes)
    return {'unique_events': len(found), 'repeat_detections': len(events) - len(found),
            'by_phone_class_unique': dict(by_class)}


class PatrolProcessor:
    """Processes capture-day uploads using the components of a BatchProcessor."""

    def __init__(self, bp):
        """
        Args:
            bp: an initialised src.main.BatchProcessor (models loaded, managers ready)
        """
        self.bp = bp
        self.cfg = bp.proc_config
        self.s3 = bp.s3
        self.db = bp.db
        self.root = self.cfg.patrol_key_root
        self.processed_prefix = self.cfg.processed_prefix.rstrip('/') + '/'
        self.work_base = os.path.join(self.cfg.local_tmp_base, 'patrol')

        self.t_processed = bp.processed_videos_table
        self.t_events = self.cfg.patrol_table_name('patrol_events')
        self.t_days = self.cfg.patrol_table_name('device_days')
        self.t_coverage = self.cfg.patrol_table_name('coverage')
        for name, kind in ((self.t_events, 'patrol_events'), (self.t_days, 'device_days'), (self.t_coverage, 'coverage')):
            self.db.create_table_if_not_exists(name, kind)

        # City lookup: the legacy geocoder, or free Nominatim when no API key is configured.
        self.city_utils = bp.city_utils
        if not (bp.city_utils.api_key or bp.city_utils.provider == 'nominatim'):
            logger.info("No geocoding API key configured; using Nominatim (1 request/s) for city lookup")
            self.city_utils = CityLocationUtils(provider='nominatim')
        self._city_cache: Dict[str, Tuple[str, str]] = {}
        self._last_nominatim = 0.0

        self.stats = Counter()
        self._events_done = 0
        # Dates whose events/sensor logs are redone even though they are checkpointed
        self.reprocess_dates = {d.strip() for d in os.environ.get('PATROL_REPROCESS_DATES', '').split(',') if d.strip()}

    # ------------------------------------------------------------------
    # Entry point
    # ------------------------------------------------------------------

    def run(self) -> Dict[str, int]:
        logger.info("=" * 80)
        logger.info(f"AI Patrol processing (key root: '{self.root or '<production>'}')")
        objects = self.s3.list_objects(f"{self.root}patrol/") + self.s3.list_objects(f"{self.root}csv/")
        events, days, unrecognized = group_objects(objects, self.root)
        self.stats['unrecognized_keys'] = len(unrecognized)
        for key in unrecognized[:20]:
            logger.warning(f"Unrecognized key ignored: {key}")

        only = {d.strip() for d in self.cfg.patrol_only_dates.split(',') if d.strip()}
        units = sorted({(k[0], k[1]) for k in events} | set(days))
        if only:
            units = [u for u in units if u[0] in only]
        logger.info(f"Found {len(events)} events and {len(days)} sensor-log days in {len(units)} device-days")

        checkpoints: Dict[str, Dict[str, Dict[str, Any]]] = {}
        for dt, device in units:
            if self.cfg.patrol_max_events and self._events_done >= self.cfg.patrol_max_events:
                logger.info("PATROL_MAX_EVENTS reached; stopping")
                break
            if device not in checkpoints:
                rows = self.db.query_partition(self.t_processed, 'device_id', device)
                checkpoints[device] = {r['video_key']: r for r in rows}
            day_events = [e for k, e in events.items() if k[0] == dt and k[1] == device]
            try:
                self._process_device_day(dt, device, day_events, days.get((dt, device)), checkpoints[device])
            except Exception as e:
                logger.error(f"Device-day {device}/{dt} failed: {e}", exc_info=True)
                self.stats['device_day_errors'] += 1
            finally:
                shutil.rmtree(os.path.join(self.work_base, device, dt), ignore_errors=True)

        logger.info(f"AI Patrol processing complete: {dict(self.stats)}")
        logger.info("=" * 80)
        return dict(self.stats)

    # ------------------------------------------------------------------
    # One device-day
    # ------------------------------------------------------------------

    def _needs_processing(self, ev: PatrolEventKeys, cp: Optional[Dict[str, Any]]) -> bool:
        if ev.json_obj is None:
            return False  # JSON is uploaded last: no JSON = still uploading or orphan media
        if cp is None or ev.dt in self.reprocess_dates:
            return True
        if cp.get('source_modified') != _iso(ev.json_obj['last_modified']):
            return True   # sidecar re-uploaded
        if cp.get('media_status') == 'missing' and ev.media_obj is not None:
            return True   # media arrived after the sidecar
        return False

    def _process_device_day(self, dt: str, device: str, day_events: List[PatrolEventKeys],
                            csv_day: Optional[CsvDayKeys], cps: Dict[str, Dict[str, Any]]):
        work = os.path.join(self.work_base, device, dt)
        os.makedirs(work, exist_ok=True)

        todo = [e for e in day_events if self._needs_processing(e, cps.get(e.checkpoint_key))]
        if self.cfg.patrol_max_events:
            todo = todo[:max(0, self.cfg.patrol_max_events - self._events_done)]
        csv_cp = cps.get(f"csv#{dt}")
        csv_changed = csv_day is not None and (csv_cp is None or csv_cp.get('signature') != csv_day.signature()
                                               or dt in self.reprocess_dates)

        now = datetime.now(timezone.utc)
        orphans = [e for e in day_events if e.json_obj is None and e.media_obj is not None
                   and (now - e.media_obj['last_modified']).total_seconds() > ORPHAN_MEDIA_AFTER_S]

        if not todo and not csv_changed:
            logger.debug(f"{device}/{dt}: nothing new")
            return
        logger.info(f"Device-day {device}/{dt}: {len(todo)} new/changed events, sensor log changed={csv_changed}")

        # Sensor log for the day (needed for event evidence and/or its own statistics)
        df = None
        csv_info = None
        if csv_day is not None:
            try:
                part_paths = []
                for offset, obj in sorted(csv_day.parts, key=lambda p: p[0]):
                    local = os.path.join(work, 'csv', obj['name'])
                    self.s3.download_file(obj['key'], local)
                    part_paths.append((offset, local))
                csv_info = sd.assemble_parts(part_paths, os.path.join(work, 'csv', f'{dt}.day.csv'))
                df = sd.load_day(os.path.join(work, 'csv', f'{dt}.day.csv'), dt)
            except Exception as e:
                logger.error(f"Sensor log {device}/{dt} unreadable: {e}", exc_info=True)
                self.stats['csv_errors'] += 1
                df = None

        # Clips first: their rotation hints tell how the phone was held for the photos.
        session_hints: Dict[str, int] = {}
        stored = self.db.query_partition(self.t_events, 'device_day', f"{device}#{dt}")
        for item in stored:
            if item.get('session_id') and item.get('rotation_hint_deg') is not None:
                session_hints[item['session_id']] = int(item['rotation_hint_deg'])
        day = self._same_pothole_day(dt, day_events, cps, work)
        for ev in sorted(todo, key=lambda e: (e.folder != 'clips', e.stem)):
            try:
                self._process_event(ev, df, session_hints, work, cps, day)
                self._events_done += 1
            except Exception as e:
                # Not checkpointed: retried on the next run
                logger.error(f"Event {ev.checkpoint_key} failed: {e}", exc_info=True)
                self.stats['event_errors'] += 1

        csv_block = None
        if csv_changed and df is not None:
            csv_block = self._process_sensor_day(dt, device, df, csv_info, csv_day)
        elif csv_changed and df is None:
            csv_block = {'status': 'unreadable'}

        self._write_device_day(dt, device, csv_block, cps, orphans)

        if csv_changed:
            self.db.mark_video_processed(
                self.t_processed, device, dt, f"csv#{dt}", status='processed' if df is not None else 'skipped',
                report_data={'kind': 'sensor_day', 'signature': csv_day.signature(), 'video_key': f"csv#{dt}"})
            cps[f"csv#{dt}"] = {'signature': csv_day.signature()}

    def _same_pothole_day(self, dt: str, day_events: List[PatrolEventKeys], cps: Dict[str, Dict[str, Any]],
                          work: str) -> Dict[str, Any]:
        """
        Which of the day's clips and photos show the same pothole (src/processing/same_pothole.py),
        and which of those groups already reached the hex tables in an earlier run.
        """
        same_dir = os.path.join(work, 'same_pothole')
        os.makedirs(same_dir, exist_ok=True)
        dets, counted = [], {}
        for ev in day_events:
            if ev.json_obj is None:
                continue
            try:
                raw = self.s3.s3_client.get_object(Bucket=self.s3.bucket_name, Key=ev.json_obj['key'])['Body'].read()
                event = parse_sidecar(raw, ev.dt, ev.device_id, ev.folder)
            except Exception:
                continue   # rejected sidecars are reported when the event itself is processed
            dets.append(detection(ev.stem, 'clip' if ev.folder == 'clips' else 'photo', event['timestamp_ms'],
                                  event['phone_classes'], event['phone_boxes'],
                                  [t for t in event['triggers'] if t.get('source') == 'cv'], event['clip'],
                                  media=self._media_file(ev, same_dir)))
        group_of = groups(dets)
        for d in dets:
            folder = 'clip' if d.kind == 'clip' else 'detection'
            if (cps.get(f"patrol#{dt}#{folder}#{d.id}") or {}).get('aggregated'):
                counted.setdefault(group_of[d.id], d.id)
        return {'group_of': group_of, 'counted': counted}

    def _media_file(self, ev: PatrolEventKeys, folder: str):
        """Downloads a clip / photo only if the same-pothole check needs to look at it."""
        def fetch():
            if ev.media_obj is None:
                return None
            local = os.path.join(folder, ev.media_obj['name'])
            try:
                if not os.path.exists(local):
                    self.s3.download_file(ev.media_obj['key'], local)
                return local if os.path.exists(local) else None
            except Exception as e:
                logger.warning(f"Same-pothole check could not read {ev.media_obj['key']}: {e}")
                return None
        return fetch

    # ------------------------------------------------------------------
    # One event (clip or detection photo)
    # ------------------------------------------------------------------

    def _process_event(self, ev: PatrolEventKeys, df, session_hints: Dict[str, int], work: str, cps,
                       day: Optional[Dict[str, Any]] = None):
        raw = self.s3.s3_client.get_object(Bucket=self.s3.bucket_name, Key=ev.json_obj['key'])['Body'].read()
        try:
            event = parse_sidecar(raw, ev.dt, ev.device_id, ev.folder)
        except SidecarError as err:
            logger.warning(f"Rejected {ev.json_obj['key']}: {err}")
            self._checkpoint(ev, status='skipped', extra={'skip_reason': str(err)})
            cps[ev.checkpoint_key] = {'source_modified': _iso(ev.json_obj['last_modified']), 'status': 'skipped'}
            self.stats['events_rejected'] += 1
            return

        if ev.folder == 'clips' and event['clip'].get('rotation_hint_deg') is not None:
            session_hints[event['session_id']] = int(event['clip']['rotation_hint_deg'])

        # --- Same pothole as another clip / photo of the day? ------------------------------
        # One pothole can arrive as several clips and photos; the first of them to reach the
        # hex tables stands for it, so it is counted there only once.
        day = day if day is not None else {'group_of': {}, 'counted': {}}
        group = day['group_of'].get(ev.stem, ev.stem)

        upload_delay_h = (ev.json_obj['last_modified'].timestamp() * 1000 - event['timestamp_ms']) / 3.6e6

        # --- Sensor evidence and location ---------------------------------------------
        window = sd.event_window(self.bp.sensor_analyzer, df, event['timestamp_ms'], self.cfg.event_window_ms) \
            if df is not None else None
        lat, lon, gps_source = event['lat'], event['lon'], 'sidecar' if event['lat'] is not None else 'none'
        if lat is None and df is not None:
            fix = sd.gps_at(df, event['timestamp_ms'], self.cfg.gps_fallback_tolerance_ms)
            if fix:
                lat, lon, gps_source = fix[0], fix[1], 'sensor_log'

        # --- Server-side CV on the media ----------------------------------------------
        media_status = 'missing'
        cv = None
        if ev.media_obj is not None:
            local = os.path.join(work, ev.folder, ev.media_obj['name'])
            self.s3.download_file(ev.media_obj['key'], local)
            try:
                if ev.folder == 'clips':
                    cv = self._clip_cv(local, event, ev)
                else:
                    cv = self._photo_cv(local, event, ev, session_hints.get(event['session_id']))
                media_status = 'ok' if cv else 'unreadable'
            finally:
                try:
                    os.remove(local)
                except OSError:
                    pass

        # --- Evidence, classification ----------------------------------------------------
        server_potholes = int(cv['server_potholes']) if cv else 0
        evidence = []
        if 'pothole' in event['phone_classes']:
            evidence.append('phone_cv')
        if 'sensor' in event['trigger_sources'] or (window and window.get('pothole_flag_rows', 0) > 0):
            evidence.append('sensor')
        if 'ROAD_DAMAGE' in event['voice_categories']:
            evidence.append('voice')
        if server_potholes > 0:
            evidence.append('server_cv')
        confidence_level = 'high' if len(evidence) >= 3 else ('medium' if len(evidence) == 2 else 'low')

        if server_potholes > 0 or 'pothole' in event['phone_classes'] or 'ROAD_DAMAGE' in event['voice_categories']:
            event_type = 'pothole'
        elif 'manhole' in event['phone_classes']:
            event_type = 'manhole'
        elif 'TRAFFIC_VIOLATION' in event['voice_categories']:
            event_type = 'traffic_violation'
        elif 'GARBAGE_DUMP' in event['voice_categories']:
            event_type = 'garbage_dump'
        else:
            event_type = 'bump'   # sensor-only trigger

        if 'pothole' in event['phone_classes'] and cv is not None:
            server_check = 'confirmed' if server_potholes > 0 else 'not_confirmed'
        elif cv is None:
            server_check = 'no_media'
        else:
            if event_type == 'manhole':
                # Only a damage model that knows manholes (RF-DETR) can check these
                server_check = ('confirmed' if cv.get('server_manholes', 0) > 0 else 'not_confirmed') \
                    if cv.get('knows_manholes') else 'not_applicable'
            else:
                server_check = 'found' if server_potholes > 0 else 'none'

        agg = cv['aggregated'] if cv else {}
        severity = float(agg.get('damage_severity_score', 0.0))
        comfort = (window or {}).get('ride_comfort_score', 50.0)
        if severity >= SEVERITY_SEVERE or server_potholes >= 3 or confidence_level == 'high':
            road_condition = 'bad'
        elif severity >= SEVERITY_MODERATE or server_potholes >= 1 or comfort < 40 or confidence_level == 'medium':
            road_condition = 'moderate'
        else:
            road_condition = 'good'

        # --- Location, city --------------------------------------------------------------
        city, state, hex_damage, hex_congestion = None, None, None, None
        if lat is not None:
            city, state = self._city_for(lat, lon)
            hex_damage = self.bp.location_utils.lat_lon_to_h3(lat, lon, resolution=self.cfg.h3_resolution_damage)
            hex_congestion = self.bp.location_utils.lat_lon_to_h3(lat, lon, resolution=self.cfg.h3_resolution_congestion)

        media_uri = self.s3.get_s3_uri(ev.media_obj['key']) if ev.media_obj else None
        annotated_uri = cv.get('annotated_uri') if cv else None
        display_uri = annotated_uri or media_uri

        # --- road_patrol_events item -----------------------------------------------------
        item = {
            'device_day': f"{ev.device_id}#{ev.dt}",
            'event_sk': f"{event['timestamp_ms']}#{event['kind']}#{ev.stem}",
            'device_id': ev.device_id,
            'date': ev.dt,
            'kind': event['kind'],
            'stem': ev.stem,
            'event_id': event['event_id'],
            'session_id': event['session_id'],
            'app_version': event['app_version'],
            'schema_version': event['schema_version'],
            'timestamp_ms': event['timestamp_ms'],
            'time_ist': event['time_ist'],
            'hour_ist': event['hour_ist'],
            'lat': lat, 'lon': lon, 'gps_source': gps_source,
            'city': city, 'state': state,
            'hex_id_damage': hex_damage,
            'speed_kmh': round(event['speed_mps'] * 3.6, 1) if event['speed_mps'] is not None
                         else (window or {}).get('speed_kmh'),
            'event_type': event_type,
            'trigger_sources': event['trigger_sources'],
            'triggers': event['triggers'],
            'phone_classes': event['phone_classes'],
            'phone_max_confidence': round(event['phone_max_confidence'], 3),
            'phone_boxes': event['phone_boxes'],
            'voice_categories': event['voice_categories'],
            'sensor_trigger_rms': event['sensor_trigger_rms'],
            'evidence': evidence,
            'confidence_level': confidence_level,
            'server_check': server_check,
            'server_potholes': server_potholes,
            'server_manholes': int(cv.get('server_manholes', 0)) if cv else None,
            'server_box_iou': cv.get('best_iou') if cv else None,
            'server_classes': cv.get('server_classes') if cv else None,
            'vehicle_count_peak': int(agg.get('peak_vehicle_count', 0)) if cv else None,
            'damage_severity_score': round(severity, 2),
            'road_condition': road_condition,
            'sensor': window,
            'media_status': media_status,
            'media_uri': media_uri,
            'annotated_uri': annotated_uri,
            'json_uri': self.s3.get_s3_uri(ev.json_obj['key']),
            'rotation_hint_deg': event['clip'].get('rotation_hint_deg') if event['clip'] else None,
            'duration_ms': event['clip'].get('duration_ms') if event['clip'] else None,
            'same_pothole_as': group if group != ev.stem else None,
            'upload_delay_hours': round(upload_delay_h, 2),
            'processed_at': datetime.utcnow().isoformat(),
        }
        self.db.put_plain_item(self.t_events, item)

        # --- Legacy hex tables (only located events with readable media, once) -------------
        # Once per event and city: a re-run only re-aggregates if the event's city changed
        # (e.g. a failed geocode fixed), so the same table never counts an event twice.
        prev = cps.get(ev.checkpoint_key) or {}
        prev_city = prev.get('aggregated_city') or prev.get('city') or self.cfg.default_city
        aggregate = lat is not None and cv is not None and (
            not prev.get('aggregated') or prev_city != (city or self.cfg.default_city))
        report: Dict[str, Any] = {'kind': f"patrol_{event['kind']}", 'media_status': media_status,
                                  'event_type': event_type, 'confidence_level': confidence_level}
        counted_with = day['counted'].get(group)
        if counted_with and counted_with != ev.stem:
            aggregate = False   # this pothole is already in the hex tables through another clip / photo
            report['counted_with'] = counted_with
            self.stats['same_pothole_not_recounted'] += 1
        if aggregate and (ev.folder == 'clips' or event_type == 'pothole'):
            self._update_hex_tables(ev, event, cv, window, lat, lon, city, state, hex_damage, display_uri, severity)
            report['aggregated'] = True
            report['aggregated_city'] = city or self.cfg.default_city
            day['counted'].setdefault(group, ev.stem)
        elif prev.get('aggregated'):
            report['aggregated'] = True
            report['aggregated_city'] = prev_city
        if lat is not None and ev.folder == 'clips':
            # Same fields as the legacy per-video report, so clips appear as map pins.
            derived = window or {}
            report.update({
                'lat': lat, 'lon': lon, 'hex_id_damage': hex_damage, 'hex_id_congestion': hex_congestion,
                'road_condition': road_condition, 'damage_severity_score': round(severity, 2),
                'total_potholes': server_potholes, 'total_cracks': 0,
                'pothole_events_count': 1 if 'sensor' in evidence else 0,
                'road_damage_area_avg': round(float(agg.get('road_damage_area_avg', 0.0)), 6),
                'damage_frequency': round(float(agg.get('damage_frequency', 0.0)), 2),
                'prophet_classification': damage_class(severity),
                'velocity_avg': item['speed_kmh'],   # None (dropped on write) = speed unknown
                'vehicle_count_avg': round(float(agg.get('total_vehicle_count_avg', 0.0)), 3),
                'total_vehicle_count': int(agg.get('total_vehicle_count', 0)),
                'peak_vehicle_count': int(agg.get('peak_vehicle_count', 0)),
                'congestion_level': self.bp.metrics_calculator.calculate_congestion_level(
                    item['speed_kmh'], vehicle_density=float(agg.get('traffic_density', 0.0)),
                    peak_vehicles=float(agg.get('peak_vehicle_count', 0))),
                'roughness_index': derived.get('roughness_index', 0),
                'ride_comfort_score': derived.get('ride_comfort_score', 50),
                'spike_index': derived.get('spike_index', 0),
                'video_url': display_uri, 'city': city, 'state': state,
                'frames_processed': int(agg.get('frames_processed', 0)),
                'duration_seconds': round((event['clip'].get('duration_ms') or 0) / 1000.0, 2),
                'evidence': evidence, 'server_check': server_check,
            })
        self._checkpoint(ev, status='processed', extra=report)
        cps[ev.checkpoint_key] = {'source_modified': _iso(ev.json_obj['last_modified']),
                                  'status': 'processed', 'media_status': media_status,
                                  'aggregated': report.get('aggregated', False),
                                  'aggregated_city': report.get('aggregated_city')}
        self.stats[f"{event['kind']}s_processed"] += 1
        self.stats[f"server_{server_check}"] += 1

    def _checkpoint(self, ev: PatrolEventKeys, status: str, extra: Dict[str, Any]):
        extra = dict(extra)
        extra['video_key'] = ev.checkpoint_key
        extra['source_modified'] = _iso(ev.json_obj['last_modified'])
        self.db.mark_video_processed(self.t_processed, ev.device_id, ev.dt, ev.stem, status=status, report_data=extra)

    # ------------------------------------------------------------------
    # Server CV
    # ------------------------------------------------------------------

    def _detect(self, frames: List) -> Tuple[List[Dict], List[Dict]]:
        """Run both legacy YOLO models over frames in batches; returns per-frame results."""
        dm = self.bp.detection_model
        dm.reset_trackers()
        area = frames[0].shape[0] * frames[0].shape[1]
        bs = max(1, int(getattr(self.cfg, 'batch_size', 8)))
        veh, dmg = [], []
        for i in range(0, len(frames), bs):
            v, d = dm.detect_batch_parallel(frames[i:i + bs], area, use_tracking=True)
            veh.extend(v)
            dmg.extend(d)
        return veh, dmg

    def _server_boxes(self, damage: Dict[str, Any], w: int, h: int, include_other: bool = False) -> List[Dict[str, Any]]:
        """Server pothole boxes (normalized); with include_other also cracks, manholes, garbage, etc."""
        boxes = [{**pm.xyxy_to_norm(b, w, h), 'class': lbl, 'confidence': float(c)}
                 for b, c, lbl in zip(damage.get('bboxes', []), damage.get('confidences', []), damage.get('labels', []))]
        if include_other:
            boxes += [{**pm.xyxy_to_norm(o['bbox'], w, h), 'class': o['label'], 'confidence': float(o['confidence'])}
                      for o in damage.get('other_boxes', [])]
        return boxes

    def _knows_manholes(self) -> bool:
        names = getattr(self.bp.detection_model.damage_model, 'class_names', None) or []
        return any('manhole' in str(n).lower() for n in names)

    def _clip_cv(self, path: str, event: Dict[str, Any], ev: PatrolEventKeys) -> Optional[Dict[str, Any]]:
        clip = event['clip'] or {}
        raw = pm.read_clip_frames(path, clip.get('width') or 1280, clip.get('height') or 720)
        if not raw:
            return None
        rot = pm.clip_upright_rotation(clip.get('rotation_hint_deg'))
        frames = [pm.rotate(f, rot) for f in raw]
        veh, dmg = self._detect(frames)
        frame_results = [{'frame_num': i, 'vehicle_detections': veh[i] if i < len(veh) else {},
                          'damage_detections': dmg[i] if i < len(dmg) else {}} for i in range(len(frames))]
        aggregated = self.bp._aggregate_metrics(frame_results)
        h, w = frames[0].shape[:2]
        server_classes = sorted({lbl for d in dmg for lbl in d.get('labels', [])}
                                | {o['label'] for d in dmg for o in d.get('other_boxes', [])})
        result = {
            'aggregated': aggregated,
            'server_potholes': aggregated.get('road_damage_counts', {}).get('potholes', 0),
            'server_manholes': aggregated.get('other_object_counts', {}).get('manholes', 0),
            'knows_manholes': self._knows_manholes(),
            'server_classes': server_classes,
            'frames': len(frames),
        }
        if self.cfg.patrol_annotate:
            annotated = []
            for f, d in zip(frames, dmg):
                out = pm.draw_norm_boxes(f.copy(), self._server_boxes(d, w, h, include_other=True), pm.SERVER_COLOR, 'server')
                annotated.append(out)
            fps = len(frames) / max((clip.get('duration_ms') or 0) / 1000.0, 0.5)
            out_path = os.path.join(os.path.dirname(path), f"{ev.stem}_annotated.mp4")
            if pm.write_h264(annotated, out_path, fps):
                result['annotated_uri'] = self._upload_processed(out_path, ev, f"{ev.stem}_annotated.mp4")
        return result

    def _photo_cv(self, path: str, event: Dict[str, Any], ev: PatrolEventKeys,
                  session_hint: Optional[int]) -> Optional[Dict[str, Any]]:
        img = cv2.imread(path)
        if img is None:
            return None
        rot = pm.photo_upright_rotation(session_hint)
        up = pm.rotate(img, rot)
        h, w = up.shape[:2]
        veh, dmg = self._detect([up])
        aggregated = self.bp._aggregate_metrics([{'frame_num': 0, 'vehicle_detections': veh[0], 'damage_detections': dmg[0]}])
        server = self._server_boxes(dmg[0], w, h)
        phone = [pm.rotate_norm_box(b, rot) for b in event['phone_boxes']]
        best_iou = max((pm.iou(p, s) for p in phone if p.get('class') == 'pothole' for s in server), default=0.0)
        result = {
            'aggregated': aggregated,
            'server_potholes': len(server),
            'server_manholes': int(dmg[0].get('manholes', 0)),
            'knows_manholes': self._knows_manholes(),
            'server_classes': sorted(set(dmg[0].get('labels', [])) | {o['label'] for o in dmg[0].get('other_boxes', [])}),
            'best_iou': round(best_iou, 3),
        }
        if self.cfg.patrol_annotate:
            out = pm.draw_norm_boxes(up.copy(), phone, pm.PHONE_COLOR, 'phone')
            out = pm.draw_norm_boxes(out, self._server_boxes(dmg[0], w, h, include_other=True), pm.SERVER_COLOR, 'server')
            out_path = os.path.join(os.path.dirname(path), f"{ev.stem}_annotated.jpg")
            if cv2.imwrite(out_path, out, [cv2.IMWRITE_JPEG_QUALITY, 85]):
                result['annotated_uri'] = self._upload_processed(out_path, ev, f"{ev.stem}_annotated.jpg")
        return result

    def _upload_processed(self, local_path: str, ev: PatrolEventKeys, name: str) -> Optional[str]:
        """Upload under processed/ only. Originals are never touched."""
        key = f"{self.root}{self.processed_prefix}patrol/dt={ev.dt}/device={ev.device_id}/{ev.folder}/{name}"
        if not key.startswith(f"{self.root}{self.processed_prefix}"):
            raise RuntimeError(f"refusing to write outside {self.processed_prefix}: {key}")
        try:
            return self.s3.upload_file(local_path, key)
        except Exception as e:
            logger.warning(f"Annotated upload failed for {key}: {e}")
            return None
        finally:
            try:
                os.remove(local_path)
            except OSError:
                pass

    # ------------------------------------------------------------------
    # Legacy hex tables
    # ------------------------------------------------------------------

    def _update_hex_tables(self, ev, event, cv, window, lat, lon, city, state, hex_damage, video_uri, severity):
        agg = cv['aggregated']
        city_name = city or self.cfg.default_city
        location = {'lat': lat, 'lon': lon, 'city': city_name, 'state': state or ''}
        sensor_avgs = (window or {}).get('sensor_averages') or {}
        derived = {k: (window or {}).get(k, d) for k, d in (
            ('roughness_index', 0.0), ('spike_index', 0.0), ('vertical_displacement', 0.0),
            ('jerk_magnitude', 0.0), ('ride_comfort_score', 50.0))}

        damage_table = self.cfg.get_damage_table_name(city_name)
        self.db.create_table_if_not_exists(damage_table, 'damage')
        self.db.update_damage_metrics(damage_table, hex_damage, {
            'sensor_metrics': sensor_avgs,
            'derived_metrics': derived,
            'road_damage_area_avg': agg.get('road_damage_area_avg', 0.0),
            'damage_severity_score': severity,
            'damage_frequency': agg.get('damage_frequency', 0.0),
            'total_potholes': cv['server_potholes'],
            'total_cracks': agg.get('road_damage_counts', {}).get('road_cracks', 0),
            'pothole_events_count': 1 if ('sensor' in event['trigger_sources']) else 0,
            'prophet_classification': damage_class(severity),
            'location': location,
            'videos': [video_uri] if video_uri else [],
        })
        self.stats['damage_hex_updates'] += 1

        if ev.folder != 'clips':
            return
        # None when neither the sidecar nor the sensor log has a speed: unknown, not standing still
        velocity = round(event['speed_mps'] * 3.6, 2) if event['speed_mps'] is not None \
            else (window or {}).get('speed_kmh')
        comp = self.bp.metrics_calculator.classify_vehicle_composition(agg.get('total_detections', {}))
        road_name = 'Unknown'
        if self.cfg.enable_geocoding:
            try:
                road_name = self.bp.location_utils.reverse_geocode(lat, lon) or 'Unknown'
            except Exception as e:
                logger.debug(f"Road name lookup failed: {e}")
        congestion_table = self.cfg.get_congestion_table_name(city_name)
        self.db.create_table_if_not_exists(congestion_table, 'congestion')
        hex_congestion = self.bp.location_utils.lat_lon_to_h3(lat, lon, resolution=self.cfg.h3_resolution_congestion)
        self.db.update_congestion_metrics(congestion_table, hex_congestion, {
            'velocity_avg': velocity,
            'vehicle_count_avg': agg.get('total_vehicle_count_avg', 0.0),
            'vehicle_composition': {k: comp.get(k, 0.0) for k in ('light', 'medium', 'heavy')},
            'vehicle_detailed': self.bp.metrics_calculator.vehicles_per_frame(
                comp.get('detailed', {}), agg.get('frames_processed', 0)),
            'traffic_density': agg.get('traffic_density', 0.0),
            'peak_vehicle_count': agg.get('peak_vehicle_count', 0),
            'road_name': road_name,
            'peak_hour_flag': self.cfg.is_peak_hour(event['hour_ist']),
            'congestion_level': self.bp.metrics_calculator.calculate_congestion_level(
                velocity, vehicle_density=agg.get('traffic_density', 0.0),
                peak_vehicles=agg.get('peak_vehicle_count', 0)),
            'location': location,
            'videos': [video_uri] if video_uri else [],
        })
        self.stats['congestion_hex_updates'] += 1

    # ------------------------------------------------------------------
    # Sensor log: day statistics + road coverage
    # ------------------------------------------------------------------

    def _road_quality(self, roughness: float) -> str:
        if roughness <= self.cfg.roughness_smooth_max:
            return 'smooth'
        if roughness <= self.cfg.roughness_fair_max:
            return 'fair'
        return 'rough'

    def _process_sensor_day(self, dt, device, df, csv_info, csv_day: CsvDayKeys) -> Dict[str, Any]:
        stats = sd.day_stats(df)
        stats.update({'parts': csv_info['parts'], 'bytes': csv_info['bytes'],
                      'contiguous': csv_info['contiguous'], 'gaps': csv_info['gaps'],
                      'last_part_uploaded': _iso(max(o['last_modified'] for _, o in csv_day.parts)),
                      'status': 'ok'})
        hexes = sd.add_relative_bumpiness(sd.road_coverage(self.bp.sensor_analyzer, df, self.cfg.coverage_h3_resolution))
        stats['coverage_hexes'] = len(hexes)
        if hexes:
            self._write_coverage(dt, device, hexes)
        self.stats['sensor_days_processed'] += 1
        return stats

    def _write_coverage(self, dt: str, device: str, hexes: List[Dict[str, Any]]):
        day_key = f"{device}#{dt}"
        existing = {i['hex_id']: i for i in self.db.batch_get(self.t_coverage, [{'hex_id': h['hex_id']} for h in hexes])}
        items = []
        now = datetime.utcnow().isoformat()
        for h in hexes:
            item = existing.get(h['hex_id']) or {'hex_id': h['hex_id'], 'days': {}}
            days = {k: {kk: float(vv) for kk, vv in v.items()} for k, v in (item.get('days') or {}).items()}
            days[day_key] = {k: h[k] for k in ('samples', 'seconds', 'pothole_flags', 'speed_avg_kmh', 'last_ms',
                                               'roughness_index', 'spike_index', 'vertical_displacement', 'bumpiness',
                                               'jerk_magnitude', 'ride_comfort_score')}
            total = sum(d['samples'] for d in days.values()) or 1.0

            def wavg(k, default=0.0):
                return sum(d.get(k, default) * d['samples'] for d in days.values()) / total

            city, state = self._city_for(h['lat'], h['lon'], self.cfg.coverage_city_lookup_h3_resolution)
            rough = wavg('roughness_index')
            items.append({
                'hex_id': h['hex_id'],
                'h3_resolution': self.cfg.coverage_h3_resolution,
                'city': city or self.cfg.default_city, 'state': state,
                'location': {'lat': h['lat'], 'lon': h['lon'], 'city': city or self.cfg.default_city, 'state': state},
                'days': days,
                'passes': len(days),
                'devices': sorted({k.split('#')[0] for k in days}),
                'samples': int(total),
                'seconds': round(sum(d['seconds'] for d in days.values()), 1),
                'pothole_flags': int(sum(d['pothole_flags'] for d in days.values())),
                'speed_avg_kmh': round(wavg('speed_avg_kmh'), 1),
                'roughness_index': round(rough, 4),
                'spike_index': round(wavg('spike_index'), 4),
                'vertical_displacement': round(wavg('vertical_displacement'), 4),
                'jerk_magnitude': round(wavg('jerk_magnitude'), 4),
                'ride_comfort_score': round(wavg('ride_comfort_score'), 2),
                'road_quality': self._road_quality(rough),   # absolute roughness bands; not shown (unreliable across drives)
                'bumpiness': round(wavg('bumpiness', 1.0), 3),   # days written before bumpiness count as usual
                'bumpiness_level': sd.bumpiness_level(wavg('bumpiness', 1.0)),
                'last_ms': int(max(d['last_ms'] for d in days.values())),
                'last_updated': now,
            })
        self.db.batch_put_sanitized(self.t_coverage, items)
        self.stats['coverage_hexes_written'] += len(items)

    # ------------------------------------------------------------------
    # Device-day summary
    # ------------------------------------------------------------------

    def _write_device_day(self, dt, device, csv_block, cps, orphans):
        events = self.db.query_partition(self.t_events, 'device_day', f"{device}#{dt}")
        rejected = [k for k, v in cps.items() if k.startswith(f"patrol#{dt}#") and v.get('status') == 'skipped']

        def count(field, values=None):
            c = Counter()
            for e in events:
                v = e.get(field)
                for x in (v if isinstance(v, list) else [v]):
                    if x not in (None, '', '-'):
                        c[str(x)] += 1
            return dict(c)

        delays = [float(e['upload_delay_hours']) for e in events if e.get('upload_delay_hours') is not None]
        summary = {
            'total': len(events),
            'clips': sum(1 for e in events if e.get('kind') == 'clip'),
            'detections': sum(1 for e in events if e.get('kind') == 'detection'),
            'with_location': sum(1 for e in events if e.get('lat') is not None),
            'rejected': len(rejected),
            'orphan_media': len(orphans),
            'by_type': count('event_type'),
            'by_source': count('trigger_sources'),
            'by_phone_class': count('phone_classes'),
            'by_voice_category': count('voice_categories'),
            'by_server_check': count('server_check'),
            'by_confidence': count('confidence_level'),
            'by_hour_ist': count('hour_ist'),
            'cities': count('city'),
            'media_missing': sum(1 for e in events if e.get('media_status') == 'missing'),
            **_unique_counts(events),
            'upload_delay_hours_median': round(statistics.median(delays), 2) if delays else None,
        }

        existing = self.db.query_partition(self.t_days, 'device_id', device, ('date', dt))
        item = existing[0] if existing else {'device_id': device, 'date': dt}
        item['events'] = summary
        if csv_block is not None:
            item['csv'] = csv_block
        versions = sorted({e.get('app_version') for e in events if e.get('app_version') not in (None, '', '-')})
        if versions:
            item['app_version'] = versions[-1]
        item['last_processed'] = datetime.utcnow().isoformat()
        self.db.put_plain_item(self.t_days, item)

    # ------------------------------------------------------------------
    # City lookup
    # ------------------------------------------------------------------

    def _geocode(self, utils: CityLocationUtils, lat: float, lon: float) -> Tuple[Optional[str], Optional[str]]:
        if utils.provider == 'nominatim':
            wait = 1.1 - (time.time() - self._last_nominatim)  # Nominatim policy: max 1 request/s
            if wait > 0:
                time.sleep(wait)
            self._last_nominatim = time.time()
        try:
            return utils.get_city_and_state(lat, lon)
        except Exception as e:
            logger.warning(f"City lookup failed: {e}")
            return None, None

    def _city_for(self, lat: float, lon: float, resolution: Optional[int] = None) -> Tuple[str, str]:
        """(sanitized city, state) of this point.

        Geocodes the point itself, not the centre of its cell (a ~5 km2 cell centre can lie in the next
        village), and reuses the answer for later points in the same H3 cell of `resolution`
        (default city_lookup_h3_resolution).
        """
        if not self.cfg.enable_city_detection:
            return self.cfg.default_city, ''
        cell = h3.latlng_to_cell(lat, lon, resolution or self.cfg.city_lookup_h3_resolution)
        if cell in self._city_cache:
            return self._city_cache[cell]
        city, state = self._geocode(self.city_utils, lat, lon)
        if not city and self.city_utils.provider != 'nominatim':
            # Configured geocoder failed (e.g. expired API key): use Nominatim for the rest of the run
            logger.warning(f"{self.city_utils.provider} city lookup failed; switching to Nominatim")
            self.city_utils = CityLocationUtils(provider='nominatim')
            city, state = self._geocode(self.city_utils, lat, lon)
        result = (self.city_utils.get_sanitized_city_name(city) if city else self.cfg.default_city, state or '')
        self._city_cache[cell] = result
        return result

#!/usr/bin/env python3
"""
Main orchestrator for AWS EC2 batch processing pipeline.
Handles end-to-end processing from S3 download to DynamoDB upload.
"""

import os
import sys
from pathlib import Path

# Ensure project root is on sys.path BEFORE any other imports
# This must happen first to avoid import conflicts
_project_root = str(Path(__file__).parent.parent.resolve())
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import json
import warnings
from datetime import datetime
from typing import List, Dict, Any, Optional, Tuple

# Use explicit absolute imports from the `src` package
from src.config import AWSConfig, ProcessingConfig, PreferencesManager
from src.data import S3Manager, LocalStorageManager
from src.processing import VideoProcessor, MetricsCalculator, SensorAnalyzer, LocationUtils, EventMerger, VideoAnnotator
from src.processing.city_location_utils import CityLocationUtils
from src.processing.road_scores import damage_severity, damage_class, SEVERITY_MODERATE, SEVERITY_SEVERE
from src.database import DynamoDBManager, MetricsAggregator
from src.models import DetectionModel, ProphetModel
from src.utils import setup_logger, get_logger

# Setup main logger
logger = setup_logger('main', log_file='/tmp/batch_processing.log')


class BatchProcessor:
    """Main batch processing orchestrator."""
    
    def __init__(self):
        """Initialize the batch processor with all components."""
        logger.info("Initializing Batch Processor")
        
        # Load configurations
        self.aws_config = AWSConfig.from_environment()
        self.proc_config = ProcessingConfig.from_environment()
        
        # Initialize managers
        self.s3 = S3Manager(self.aws_config)
        self.storage = LocalStorageManager(self.proc_config)
        
        # Define processed videos table name
        self.processed_videos_table = f"{self.proc_config.table_prefix}processed_videos"
        
        # Load preferences from S3
        self.preferences = PreferencesManager(self.s3)
        self.preferences.load_preferences()
        
        # Suppress numpy warnings if configured
        if self.preferences.suppress_numpy_warnings:
            warnings.filterwarnings('ignore', category=RuntimeWarning, module='numpy')
            logger.info("Numpy warnings suppressed per preferences")
        
        # Initialize video annotator if enabled
        self.video_annotator = None
        if self.preferences.enable_video_annotation:
            self.video_annotator = VideoAnnotator(self.preferences.annotation_settings)
            logger.info("Video annotation enabled")
        else:
            logger.info("Video annotation disabled")
        
        # Initialize processors
        self.video_processor = VideoProcessor(self.proc_config)
        self.metrics_calculator = MetricsCalculator(self.proc_config)
        self.sensor_analyzer = SensorAnalyzer(self.proc_config)
        self.location_utils = LocationUtils(self.proc_config)
        
        # Initialize city location utilities for geocoding
        api_key = self.proc_config.geocoding_api_key or self.proc_config.google_maps_api_key
        provider = self.proc_config.geocoding_provider
        self.city_utils = CityLocationUtils(api_key=api_key, provider=provider)
        logger.info(f"City location detection: {self.proc_config.enable_city_detection}")
        
        self.event_merger = EventMerger(event_window_seconds=2.5)  # 5 second total window
        
        # Initialize models
        self.detection_model = DetectionModel(self.proc_config)
        self.prophet_model = ProphetModel(self.proc_config)
        
        # Load YOLO models if paths provided
        vehicle_model_path = getattr(self.proc_config, 'vehicle_model_path', None)
        damage_model_path = getattr(self.proc_config, 'damage_model_path', None)
        
        if vehicle_model_path:
            logger.info(f"Loading vehicle model from: {vehicle_model_path}")
            self.detection_model.load_vehicle_detection_model(vehicle_model_path)
        
        if damage_model_path:
            logger.info(f"Loading damage model from: {damage_model_path}")
            self.detection_model.load_damage_detection_model(damage_model_path)
        
        # Initialize database
        self.aggregator = MetricsAggregator(self.proc_config)
        self.db = DynamoDBManager(self.aws_config, self.aggregator)
        
        # Create processed videos tracking table
        logger.info(f"Initializing processed videos table: {self.processed_videos_table}")
        self.db.create_table_if_not_exists(self.processed_videos_table, 'processed_videos')
        
        logger.info("Batch Processor initialized successfully")
    
    def process_video(
        self,
        video_path: str,
        csv_path: str,
        csv_data: Dict[str, Any],
        date_str: str,
        device_id: str
    ) -> Tuple[Optional[Dict[str, Any]], str, Optional[str]]:
        """
        Process a single video file with optimized batch inference and streaming.
        Uses parallel model execution and temporal tracking for efficiency.
        
        Args:
            video_path: Local path to video file
            csv_path: Local path to CSV file
            csv_data: Sensor data from CSV (summary)
            date_str: Date string
            device_id: Device ID
            
        Returns:
            3-tuple of (result_dict, status, reason)
            - status 'success' : result_dict contains processed data
            - status 'skipped' : no frames / invalid data; safe to retry later
            - status 'error'   : processing exception; retry on next run
        """
        try:
            video_name = os.path.basename(video_path)
            logger.info(f"Processing video: {video_name}")
            
            # Reset temporal trackers for new video
            self.detection_model.reset_trackers()
            
            # Get video metadata first (without loading frames)
            video_metadata = self.video_processor.get_video_metadata(video_path)
            frame_area = video_metadata['width'] * video_metadata['height']
            
            if frame_area == 0:
                # Fallback: read first frame for dimensions
                for frame_num, frame in self.video_processor.extract_frames_streaming(video_path, fps=4):
                    frame_area = self.video_processor.calculate_frame_area(frame)
                    break
                if frame_area == 0:
                    logger.warning(f"Could not determine frame area for {video_name} - skipping")
                    return (None, 'skipped', 'no_frame_area')
            
            # Determine if we need to store frames for annotation
            needs_annotation = self.video_annotator is not None
            batch_size = getattr(self.proc_config, 'batch_size', 8)
            
            # Process frames in batches with streaming
            vehicle_frame_results = []
            pothole_frame_results = []
            stored_frames = [] if needs_annotation else None  # Only store if annotation enabled
            
            total_frames_processed = 0
            
            for frame_batch in self.video_processor.extract_frames_batched(video_path, fps=4, batch_size=batch_size):
                frame_numbers = [fn for fn, _ in frame_batch]
                frames = [f for _, f in frame_batch]
                
                # Run both models in parallel on the batch
                vehicle_batch_results, damage_batch_results = self.detection_model.detect_batch_parallel(
                    frames, frame_area, use_tracking=True
                )
                
                # Process results for each frame in batch
                for i, (frame_num, frame) in enumerate(frame_batch):
                    vehicle_detections = vehicle_batch_results[i] if i < len(vehicle_batch_results) else {}
                    damage_detections = damage_batch_results[i] if i < len(damage_batch_results) else {}
                    
                    # Store results
                    vehicle_frame_results.append({
                        'frame_num': frame_num,
                        'vehicle_detections': vehicle_detections,
                        'damage_detections': damage_detections
                    })
                    
                    # Store pothole detections for event merger
                    if damage_detections.get('potholes', 0) > 0:
                        pothole_frame_results.append({
                            'frame_number': frame_num,
                            'bboxes': damage_detections.get('bboxes', []),
                            'confidences': damage_detections.get('confidences', [])
                        })
                    
                    # Store frame only if annotation is enabled
                    if needs_annotation:
                        stored_frames.append((frame_num, frame))
                
                total_frames_processed += len(frame_batch)
            
            if total_frames_processed == 0:
                logger.warning(f"No frames processed from {video_name} - skipping")
                return (None, 'skipped', 'no_frames')
            
            # Aggregate metrics across frames
            aggregated_metrics = self._aggregate_metrics(vehicle_frame_results)
            
            # --- Per-video GPS: extract location closest to this video's timestamp ---
            location = csv_data.get('location', {})
            lat = location.get('lat', 0.0)
            lon = location.get('lon', 0.0)
            
            # Load CSV once for both GPS lookup and per-video sensor analysis
            video_timestamp = self.event_merger.extract_video_timestamp(video_name)
            csv_df = self.sensor_analyzer.load_csv(csv_path)
            
            # Try to get more precise GPS from CSV using video timestamp
            if video_timestamp is not None and csv_df is not None and not csv_df.empty:
                per_video_lat, per_video_lon = self.sensor_analyzer.get_location_at_timestamp(
                    csv_df, video_timestamp, tolerance_seconds=30.0
                )
                if per_video_lat != 0.0 or per_video_lon != 0.0:
                    lat, lon = per_video_lat, per_video_lon
            
            # Convert to H3 hex
            hex_id = self.location_utils.lat_lon_to_h3(lat, lon)
            
            # Merge pothole detections with CSV sensor data
            merged_events = self.event_merger.merge_events(
                csv_path=csv_path,
                video_filename=video_name,
                pothole_detections=pothole_frame_results,
                fps=4.0,
                total_frames=total_frames_processed
            )
            
            # Get H3 hexagon details
            hex_center = self.location_utils.h3_to_lat_lon(hex_id)
            hex_boundary = self.location_utils.get_h3_boundary(hex_id)
            
            # Calculate video metadata
            video_duration_seconds = total_frames_processed / 4.0  # fps=4
            
            # ── Per-video sensor metrics (from this video's time window only) ──
            per_video_sensor = csv_data  # fallback: whole-CSV summary
            if video_timestamp is not None and csv_df is not None and not csv_df.empty:
                try:
                    pv = self.sensor_analyzer.analyze_sensor_data_for_window(
                        csv_df, video_timestamp, video_duration_seconds, buffer_seconds=2.0,
                    )
                    if pv.get('sample_count', 0) > 0:
                        per_video_sensor = pv
                        logger.info(f"Per-video sensor: {pv['sample_count']} rows, "
                                    f"roughness={pv['derived_metrics']['roughness_index']:.4f}")
                except Exception as pv_err:
                    logger.debug(f"Per-video sensor fallback to whole CSV: {pv_err}")
            
            # Original video S3 key
            original_s3_key = f"videos/{date_str}/{device_id}/{video_name}"
            
            # Create annotated video filename with _annotated suffix
            annotated_video_name = video_name.replace('.mp4', '_annotated.mp4')
            
            # Create annotated video if enabled
            annotated_video_url = None
            if self.video_annotator is not None and stored_frames:
                annotated_path = video_path.replace('.mp4', '_annotated.mp4')
                output_settings = self.preferences.output_settings
                try:
                    result_path = self.video_annotator.create_annotated_video(
                        frames=stored_frames,
                        frame_results=vehicle_frame_results,
                        output_path=annotated_path,
                        fps=output_settings.get('fps', 4),
                        codec=output_settings.get('video_codec', 'mp4v')
                    )

                    if result_path:
                        # Upload annotated video with _annotated suffix in filename
                        s3_key = f"videos/{date_str}/{device_id}/{annotated_video_name}"
                        annotated_video_url = self.s3.upload_file(result_path, s3_key)
                        logger.info(f"Uploaded annotated video to: {annotated_video_url}")
                        # The original video is always kept in S3 (never deleted).

                        # Clean up local annotated file
                        try:
                            os.remove(result_path)
                        except OSError:
                            pass
                    else:
                        logger.warning(f"Failed to create annotated video for {video_name}")
                except Exception as ann_err:
                    logger.warning(f"Annotation failed for {video_name}: {ann_err}")
                finally:
                    stored_frames.clear()  # always free frame memory
            elif self.video_annotator is None:
                logger.debug(f"Video annotation skipped - annotator not enabled")
            elif not stored_frames:
                logger.warning(f"Video annotation skipped - no frames stored")
            
            # Create event result with enhanced metadata
            timestamp = datetime.utcnow().isoformat()
            
            # Video URL for DynamoDB (use annotated if available, else original)
            video_url = annotated_video_url if annotated_video_url else self.s3.get_s3_uri(original_s3_key)
            
            event_result = {
                'event_id': f"{device_id}_{timestamp}",
                'device_id': device_id,
                'timestamp': timestamp,
                'date': date_str,
                'video_name': video_name,
                'video_url': video_url,
                'annotated_video_url': annotated_video_url,
                'location': {
                    'lat': lat,
                    'lon': lon,
                    'hex_id': hex_id,
                    'hex_center': hex_center,
                    'hex_boundary': hex_boundary,
                    'h3_resolution': self.proc_config.h3_resolution
                },
                'video_metadata': {
                    'duration_seconds': round(video_duration_seconds, 2),
                    'total_frames': total_frames_processed,
                    'fps': 4.0,
                    'frames_analyzed': len(vehicle_frame_results)
                },
                'frames': vehicle_frame_results,
                'aggregated_metrics': aggregated_metrics,
                'sensor_data': per_video_sensor,
                'pothole_events': merged_events
            }
            
            logger.info(f"Successfully processed video: {video_name} with {len(merged_events)} pothole events")
            return (event_result, 'success', None)
            
        except Exception as e:
            logger.error(f"Error processing video {video_path}: {e}", exc_info=True)
            return (None, 'error', str(e))
    
    def process_device(self, date_str: str, device_id: str) -> Dict[str, int]:
        """
        Process all videos for a specific device on a specific date.
        
        Args:
            date_str: Date string in dd-mm-yyyy format
            device_id: Device ID
            
        Returns:
            Dict with 'processed', 'skipped', and 'failed' counts
        """
        logger.info(f"Processing device: {device_id} for date: {date_str}")
        stats = {'processed': 0, 'skipped': 0, 'failed': 0}
        
        try:
            # Get all videos FIRST (fast S3 list operation)
            video_prefix = f"videos/{date_str}/{device_id}/"
            video_objects = self.s3.list_objects(video_prefix, extension='.mp4')
            
            if not video_objects:
                logger.warning(f"No videos found for device {device_id}")
                return stats
            
            # Filter out:
            # 1. Already-annotated videos (contain '_annotated')
            # 2. Trashed files (start with '.trashed-' or '.')
            # 3. Hidden files (start with '.')
            # We only want to process original, non-trashed videos
            original_videos = [
                v for v in video_objects 
                if '_annotated' not in v['name'] 
                and not v['name'].startswith('.trashed-')
                and not v['name'].startswith('.')
            ]
            skipped_videos_count = len(video_objects) - len(original_videos)
            if skipped_videos_count > 0:
                logger.info(f"Ignoring {skipped_videos_count} videos (annotated/trashed/hidden)")
            
            if not original_videos:
                logger.info(f"No original videos to process for device {device_id} (all are annotated)")
                return stats
            
            # Check which videos are already processed BEFORE downloading CSV
            video_names = [v['name'] for v in original_videos]
            processed_videos = self.db.get_processed_videos_for_device(
                self.processed_videos_table, device_id, date_str
            )
            unprocessed_videos = [v for v in video_names if v not in processed_videos]
            skipped_count = len(video_names) - len(unprocessed_videos)
            stats['skipped'] = skipped_count
            
            if not unprocessed_videos:
                logger.info(f"All {skipped_count} videos already processed for device {device_id} (skipped)")
                return stats
            
            # Only download and process CSV if there are unprocessed videos
            csv_prefix = f"csv/{date_str}/{device_id}/"
            csv_objects = self.s3.list_objects(csv_prefix, extension='.csv')
            
            if not csv_objects:
                logger.error(f"No CSV file found for device {device_id}")
                stats['failed'] = len(unprocessed_videos)
                return stats
            
            csv_key = csv_objects[0]['key']
            csv_local_path = self.storage.get_csv_path(date_str, device_id, os.path.basename(csv_key))
            
            # Download CSV
            self.s3.download_file(csv_key, csv_local_path)
            
            # Analyze sensor data — now always returns a dict (never None)
            csv_data = self.sensor_analyzer.analyze_sensor_data(csv_local_path)
            csv_data_quality = csv_data.get('data_quality', 'none')
            if csv_data_quality == 'none':
                logger.warning(f"CSV data quality is 'none' for device {device_id} — processing with safe defaults")
            
            # Process each video
            all_events = []
            for video_name in unprocessed_videos:
                # Find video object
                video_obj = next((v for v in original_videos if v['name'] == video_name), None)
                if not video_obj:
                    stats['failed'] += 1
                    continue
                
                # Download video
                video_local_path = self.storage.get_video_path(date_str, device_id, video_name)
                self.s3.download_file(video_obj['key'], video_local_path)
                
                # Process video (pass CSV path for event merger)
                # Returns tuple: (result, status, reason)
                event_result, status, reason = self.process_video(
                    video_local_path,
                    csv_local_path,
                    csv_data,
                    date_str,
                    device_id
                )
                
                if status == 'success' and event_result:
                    # Strip large per-frame bbox list before holding in memory.
                    # aggregated_metrics already summarises everything needed;
                    # 'frames' is raw CV output not required downstream.
                    event_result.pop('frames', None)
                    all_events.append(event_result)

                    # Upload to DynamoDB first; returns per-video report dict on success
                    report = self.upload_to_dynamodb(event_result, date_str)
                    if report:
                        self.db.mark_video_processed(
                            self.processed_videos_table, device_id, date_str, video_name,
                            report_data=report
                        )
                        stats['processed'] += 1
                    else:
                        logger.warning(f"Upload failed for {video_name}, will retry next run")
                        stats['failed'] += 1
                elif status == 'skipped':
                    # Mark as skipped - can be retried later after fixing backend
                    self.db.mark_video_skipped(
                        self.processed_videos_table, device_id, date_str, video_name, 
                        reason=reason or 'unknown'
                    )
                    stats['skipped'] += 1
                    logger.info(f"Video {video_name} skipped: {reason}")
                else:
                    # Error occurred - don't mark as processed, will retry
                    stats['failed'] += 1
                    logger.warning(f"Video {video_name} failed: {reason}")
                
                # Clean up video file
                try:
                    self.storage.delete_file(video_local_path)
                except Exception:
                    pass  # Best-effort cleanup
            
            # Write combined JSON output
            if all_events:
                output_path = self.storage.get_output_path(
                    date_str,
                    device_id,
                    f"{device_id}_{date_str}.json"
                )
                
                with open(output_path, 'w') as f:
                    json.dump(all_events, f, indent=2, default=str)
                
                # Upload JSON to S3
                yyyy_mm_dd, year, month, day = self._convert_date_format(date_str)
                s3_key = f"events/year={year}/month={month}/day={day}/{device_id}_{yyyy_mm_dd}.json"
                self.s3.upload_file(output_path, s3_key)
                
                # Delete local JSON
                self.storage.delete_file(output_path)
            
            # Clean up CSV
            self.storage.delete_file(csv_local_path)
            
            logger.info(f"Device {device_id} complete: {stats['processed']} processed, {stats['skipped']} skipped, {stats['failed']} failed")
            return stats
            
        except Exception as e:
            logger.error(f"Error processing device {device_id}: {e}", exc_info=True)
            stats['failed'] += 1
            return stats
    
    def upload_to_dynamodb(self, event_result: Dict[str, Any], date_str: str) -> Optional[Dict[str, Any]]:
        """
        Upload event result to DynamoDB with city-based tables and hexagon averaging.
        Uses different H3 resolutions: H3-12 (~10m) for congestion, H3-10 (~50m) for damage.
        
        Returns a per-video report dict on success (used to enrich road_processed_videos),
        or None on failure.
        
        Args:
            event_result: Event processing result
            date_str: Date string in dd-mm-yyyy format
            
        Returns:
            Dict with per-video report data on success, None on failure
        """
        try:
            logger.info("Uploading metrics to DynamoDB")
            
            # Extract location data
            location_data = event_result.get('location', {})
            lat = location_data.get('lat', 0.0)
            lon = location_data.get('lon', 0.0)
            
            if lat == 0.0 and lon == 0.0:
                logger.warning("GPS coordinates are (0,0) — will attempt upload with zero location")
            
            # Get city and state for table naming
            city_name = self.proc_config.default_city
            state_name = None
            
            if self.proc_config.enable_city_detection:
                try:
                    detected_city, detected_state = self.city_utils.get_city_and_state(lat, lon)
                    if detected_city:
                        city_name = self.city_utils.get_sanitized_city_name(detected_city)
                        state_name = detected_state
                        logger.info(f"Detected location: {detected_city}, {detected_state}")
                    else:
                        logger.warning(f"City detection failed, using default: {city_name}")
                except Exception as e:
                    logger.warning(f"City detection error: {e}, using default: {city_name}")
            
            # Get video URL (annotated if available, else original)
            video_url = event_result.get('video_url', self.s3.get_s3_uri(f"events/{event_result['event_id']}.json"))
            
            # ===== DAMAGE METRICS (H3 Resolution 10 - ~50m radius) =====
            hex_id_damage = self.location_utils.lat_lon_to_h3(lat, lon, resolution=self.proc_config.h3_resolution_damage)
            
            sensor_data = event_result.get('sensor_data', {})
            aggregated = event_result.get('aggregated_metrics', {})
            
            # Calculate prophet_classification from damage severity score
            damage_severity = aggregated.get('damage_severity_score', 0.0)
            prophet_class = damage_class(damage_severity)
            
            damage_data = {
                'sensor_metrics': sensor_data.get('sensor_averages', {}),
                'derived_metrics': sensor_data.get('derived_metrics', {}),
                'road_damage_area_avg': aggregated.get('road_damage_area_avg', 0.0),
                'damage_severity_score': damage_severity,
                'damage_frequency': aggregated.get('damage_frequency', 0.0),
                'total_potholes': aggregated.get('road_damage_counts', {}).get('potholes', 0),
                'total_cracks': aggregated.get('road_damage_counts', {}).get('road_cracks', 0),
                'pothole_events_count': len(event_result.get('pothole_events', [])),
                'prophet_classification': prophet_class,
                'location': {
                    'lat': lat,
                    'lon': lon,
                    'city': city_name,
                    'state': state_name or ''
                },
                'videos': [video_url]
            }
            
            # Get damage table name (city-based)
            damage_table = self.proc_config.get_damage_table_name(city_name)
            logger.info(f"Creating/verifying damage table: {damage_table} (H3-{self.proc_config.h3_resolution_damage})")
            self.db.create_table_if_not_exists(damage_table, 'damage')
            
            # Update damage metrics with hexagon-based averaging
            logger.info(f"Updating damage metrics for hex {hex_id_damage}")
            self.db.update_damage_metrics(damage_table, hex_id_damage, damage_data)
            logger.info(f"[OK] Damage metrics uploaded to {damage_table}")
            
            # ===== CONGESTION METRICS (H3 Resolution 12 - ~10m radius) =====
            hex_id_congestion = self.location_utils.lat_lon_to_h3(lat, lon, resolution=self.proc_config.h3_resolution_congestion)
            
            # Get road name (skip if geocoding disabled)
            road_name = 'Unknown'
            if self.proc_config.enable_geocoding and lat != 0.0:
                try:
                    road_name = self.location_utils.reverse_geocode(lat, lon) or 'Unknown'
                except Exception as e:
                    logger.warning(f"Geocoding failed: {e}")
            
            # Check peak hour
            timestamp = datetime.fromisoformat(event_result['timestamp'])
            peak_hour_flag = self.proc_config.is_peak_hour(timestamp.hour)
            
            # Calculate congestion level with both velocity AND vehicle density
            velocity_avg = sensor_data.get('velocity_avg') or None   # 0 = no speed readings = unknown
            traffic_density = aggregated.get('traffic_density', 0.0)
            congestion_level = self.metrics_calculator.calculate_congestion_level(
                velocity_avg, vehicle_density=traffic_density,
                peak_vehicles=aggregated.get('peak_vehicle_count', 0)
            )
            
            # Get vehicle composition with detailed breakdown
            total_detections = aggregated.get('total_detections', {})
            vehicle_composition_data = self.metrics_calculator.classify_vehicle_composition(total_detections)
            
            # Extract composition percentages and detailed counts (THIS IS THE CV OUTPUT FORMAT)
            vehicle_composition = {
                'light': vehicle_composition_data.get('light', 0.0),
                'medium': vehicle_composition_data.get('medium', 0.0),
                'heavy': vehicle_composition_data.get('heavy', 0.0)
            }
            vehicle_detailed = self.metrics_calculator.vehicles_per_frame(
                vehicle_composition_data.get('detailed', {}), aggregated.get('frames_processed', 0))
            
            congestion_data = {
                'velocity_avg': velocity_avg,
                'vehicle_count_avg': aggregated.get('total_vehicle_count_avg', 0.0),
                'vehicle_composition': vehicle_composition,
                'vehicle_detailed': vehicle_detailed,  # vehicles of each class per frame: {'car': 1.2, 'bus': 0.1, ...}
                'traffic_density': aggregated.get('traffic_density', 0.0),
                'peak_vehicle_count': aggregated.get('peak_vehicle_count', 0),
                'road_name': road_name,
                'peak_hour_flag': peak_hour_flag,
                'congestion_level': congestion_level,
                'location': {
                    'lat': lat,
                    'lon': lon,
                    'city': city_name,
                    'state': state_name or ''
                },
                'videos': [video_url]
            }
            
            # Get congestion table name (city-based)
            congestion_table = self.proc_config.get_congestion_table_name(city_name)
            logger.info(f"Creating/verifying congestion table: {congestion_table} (H3-{self.proc_config.h3_resolution_congestion})")
            self.db.create_table_if_not_exists(congestion_table, 'congestion')
            
            # Update congestion metrics with hexagon-based averaging
            logger.info(f"Updating congestion metrics for hex {hex_id_congestion}")
            self.db.update_congestion_metrics(congestion_table, hex_id_congestion, congestion_data)
            logger.info(f"[OK] Congestion metrics uploaded to {congestion_table}")
            
            logger.info(f"[OK] Successfully uploaded all metrics for {city_name} (damage hex: {hex_id_damage}, congestion hex: {hex_id_congestion})")
            
            # ── Build per-video report for road_processed_videos ────────
            pothole_count = aggregated.get('road_damage_counts', {}).get('potholes', 0)
            crack_count = aggregated.get('road_damage_counts', {}).get('road_cracks', 0)
            roughness = sensor_data.get('derived_metrics', {}).get('roughness_index', 0)
            comfort = sensor_data.get('derived_metrics', {}).get('ride_comfort_score', 50)
            pothole_events_count = len(event_result.get('pothole_events', []))
            
            # Road condition: "good" if no potholes + calm sensor, else "moderate" / "bad"
            if damage_severity >= SEVERITY_SEVERE or pothole_count >= 3:
                road_condition = 'bad'
            elif damage_severity >= SEVERITY_MODERATE or pothole_count >= 1 or comfort < 40:
                road_condition = 'moderate'
            else:
                road_condition = 'good'
            
            report = {
                'lat': lat,
                'lon': lon,
                'hex_id_damage': hex_id_damage,
                'hex_id_congestion': hex_id_congestion,
                'road_condition': road_condition,
                'damage_severity_score': round(damage_severity, 2),
                'total_potholes': pothole_count,
                'total_cracks': crack_count,
                'pothole_events_count': pothole_events_count,
                'road_damage_area_avg': round(aggregated.get('road_damage_area_avg', 0), 6),
                'damage_frequency': round(aggregated.get('damage_frequency', 0), 2),
                'prophet_classification': prophet_class,
                'velocity_avg': round(velocity_avg, 2) if velocity_avg is not None else None,
                'vehicle_count_avg': round(aggregated.get('total_vehicle_count_avg', 0), 3),
                'total_vehicle_count': aggregated.get('total_vehicle_count', 0),
                'peak_vehicle_count': aggregated.get('peak_vehicle_count', 0),
                'congestion_level': congestion_level,
                'roughness_index': round(roughness, 6) if roughness else 0,
                'ride_comfort_score': round(comfort, 2) if comfort else 50,
                'spike_index': round(sensor_data.get('derived_metrics', {}).get('spike_index', 0), 6),
                'video_url': video_url,
                'city': city_name,
                'state': state_name or '',
                'frames_processed': aggregated.get('frames_processed', 0),
                'duration_seconds': event_result.get('video_metadata', {}).get('duration_seconds', 0),
            }
            
            return report
            
        except KeyError as e:
            logger.error(f"[ERROR] Missing required field: {e}")
            logger.error(f"Event keys: {list(event_result.keys())}")
            return None
        except Exception as e:
            logger.error(f"[ERROR] DynamoDB upload failed: {e}", exc_info=True)
            return None
    
    def process_date(self, date_str: str) -> Dict[str, int]:
        """
        Process all devices for a specific date.
        
        Args:
            date_str: Date string in dd-mm-yyyy format
            
        Returns:
            Dict with 'processed', 'skipped', and 'failed' counts
        """
        logger.info(f"Processing date: {date_str}")
        totals = {'processed': 0, 'skipped': 0, 'failed': 0}
        
        try:
            # Get all devices for this date
            devices = self.s3.list_devices(date_str)
            
            if not devices:
                logger.warning(f"No devices found for date {date_str}")
                return totals
            
            logger.info(f"Found {len(devices)} devices for date {date_str}")
            
            for device_id in devices:
                stats = self.process_device(date_str, device_id)
                totals['processed'] += stats['processed']
                totals['skipped'] += stats['skipped']
                totals['failed'] += stats['failed']
            
            logger.info(f"Date {date_str} complete: {totals['processed']} processed, {totals['skipped']} skipped, {totals['failed']} failed")
            
            # Clean up date files
            self.storage.cleanup_date_files(date_str)
            
            return totals
            
        except Exception as e:
            logger.error(f"Error processing date {date_str}: {e}", exc_info=True)
            totals['failed'] += 1
            return totals
    
    def run(self) -> bool:
        """
        Main entry point to run the batch processing pipeline.
        
        Returns:
            True if all processing completed successfully
        """
        logger.info("=" * 80)
        logger.info("Starting Batch Processing Pipeline")
        logger.info(f"S3 Bucket: {self.aws_config.s3_bucket_name}")
        logger.info(f"GPU Enabled: {self.proc_config.use_gpu}")
        logger.info("=" * 80)
        
        try:
            modes = self.proc_config.modes
            logger.info(f"Pipeline modes: {sorted(modes)}")
            totals = {'processed': 0, 'skipped': 0, 'failed': 0}

            if 'legacy' in modes:
                # Get all dates to process (legacy videos/<dd-MM-yyyy>/ + csv/<dd-MM-yyyy>/)
                dates = self.s3.list_dates()
                logger.info(f"Found {len(dates)} legacy dates to process")

                for date_str in dates:
                    stats = self.process_date(date_str)
                    totals['processed'] += stats['processed']
                    totals['skipped'] += stats['skipped']
                    totals['failed'] += stats['failed']

            started_at = datetime.utcnow().isoformat()
            patrol_stats = {}
            if 'patrol' in modes:
                # AI Patrol clips/photos + capture-day sensor logs (patrol/dt=..., csv/dt=...)
                from src.patrol_processor import PatrolProcessor
                patrol_stats = PatrolProcessor(self).run()
                totals['processed'] += patrol_stats.get('clips_processed', 0) + patrol_stats.get('detections_processed', 0)
                totals['skipped'] += patrol_stats.get('events_rejected', 0)
                totals['failed'] += patrol_stats.get('event_errors', 0) + patrol_stats.get('device_day_errors', 0)

            # Print summary
            logger.info("=" * 80)
            logger.info("Pipeline Complete")
            logger.info(f"  Processed: {totals['processed']} videos/events")
            logger.info(f"  Skipped:   {totals['skipped']} (already processed or rejected)")
            logger.info(f"  Failed:    {totals['failed']}")
            logger.info("=" * 80)

            # Summary shown next to the dashboard's "Process uploads" button (via batch_lambda)
            try:
                self.db.put_plain_item(self.processed_videos_table, {
                    'device_id': '_pipeline', 'video_key': 'last_run',
                    'started_at': started_at, 'finished_at': datetime.utcnow().isoformat(),
                    'modes': sorted(modes), 'totals': totals, 'patrol': patrol_stats,
                    'damage_model': os.path.basename(self.proc_config.damage_model_path),
                    'vehicle_model': os.path.basename(self.proc_config.vehicle_model_path),
                    'status': 'ok' if totals['failed'] == 0 else 'errors',
                })
            except Exception as e:
                logger.warning(f"Could not record the run summary: {e}")
            
            return totals['failed'] == 0
            
        except Exception as e:
            logger.exception(f"Fatal error in pipeline: {e}")
            return False
        finally:
            # Cleanup
            self.detection_model.unload_models()
    
    def _aggregate_metrics(self, frame_results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Aggregate metrics across all frames.
        
        Args:
            frame_results: List of frame metrics
            
        Returns:
            Aggregated metrics dictionary
        """
        if not frame_results:
            return {}
        
        # Aggregate vehicle metrics
        total_vehicle_counts = {}
        total_vehicle_coverage = []
        
        for frame in frame_results:
            vehicle_det = frame.get('vehicle_detections', {})
            
            # Aggregate counts
            for key, value in vehicle_det.items():
                if not key.endswith('_coverage') and key != 'total_vehicle_count':
                    if key in total_vehicle_counts:
                        total_vehicle_counts[key] += value
                    else:
                        total_vehicle_counts[key] = value
            
            # Collect coverage values
            if 'total_vehicle_coverage' in vehicle_det:
                total_vehicle_coverage.append(vehicle_det['total_vehicle_coverage'])
        
        # Aggregate damage metrics — peak (max visible) per frame avoids double-counting
        _DMG_KEYS = ('potholes', 'road_cracks', 'barricades', 'bad_road')
        # Reported by the RF-DETR damage model; counted, but not road damage (no effect on severity)
        _OTHER_KEYS = ('manholes', 'garbage')
        total_damage_areas = []
        peak_dmg = {k: 0 for k in _DMG_KEYS}
        peak_other = {k: 0 for k in _OTHER_KEYS}

        for frame in frame_results:
            damage_det = frame.get('damage_detections', {})
            for key in _DMG_KEYS:
                peak_dmg[key] = max(peak_dmg[key], damage_det.get(key, 0))
            for key in _OTHER_KEYS:
                peak_other[key] = max(peak_other[key], damage_det.get(key, 0))
            if 'total_damage_area' in damage_det:
                total_damage_areas.append(damage_det['total_damage_area'])

        # Calculate averages and additional metrics
        num_frames = len(frame_results)
        total_vehicles = sum(total_vehicle_counts.values())
        total_damages = sum(peak_dmg.values())

        # Damage severity (0-100): objects visible at once, share of picture covered, share of frames.
        # total_damage_area per frame is a 0-1 fraction (compute_coverage_fast).
        avg_damage_area = sum(total_damage_areas) / len(total_damage_areas) if total_damage_areas else 0
        frames_with_damage = sum(1 for area in total_damage_areas if area > 0)
        damage_frequency = frames_with_damage / num_frames * 100 if num_frames > 0 else 0
        damage_objects = peak_dmg['potholes'] + peak_dmg['road_cracks'] + peak_dmg['bad_road']
        damage_severity_score = damage_severity(damage_objects, avg_damage_area, damage_frequency)

        # Traffic density (vehicles per frame)
        traffic_density = total_vehicles / num_frames if num_frames > 0 else 0

        # Peak vehicle count in any single frame
        peak_vehicle_frame = 0
        for frame in frame_results:
            frame_count = sum(v for k, v in frame.get('vehicle_detections', {}).items()
                              if not k.endswith('_coverage') and k != 'total_vehicle_count')
            peak_vehicle_frame = max(peak_vehicle_frame, frame_count)

        return {
            'total_detections': total_vehicle_counts,
            'total_vehicle_count': total_vehicles,
            'total_vehicle_count_avg': total_vehicles / num_frames if num_frames > 0 else 0,
            'peak_vehicle_count': peak_vehicle_frame,
            'traffic_density': round(traffic_density, 2),
            'vehicle_coverage_avg': sum(total_vehicle_coverage) / len(total_vehicle_coverage) if total_vehicle_coverage else 0,
            'road_damage_counts': dict(peak_dmg),
            'other_object_counts': dict(peak_other),
            'total_damage_count': total_damages,
            'road_damage_area_avg': avg_damage_area,
            'damage_severity_score': round(damage_severity_score, 2),
            'frames_processed': num_frames,
            'frames_with_damage': frames_with_damage,
            'damage_frequency': round(damage_frequency, 2)
        }
    
    def _convert_date_format(self, date_str: str) -> tuple:
        """Convert dd-mm-yyyy to YYYY-MM-DD format."""
        dt = datetime.strptime(date_str, '%d-%m-%Y')
        yyyy_mm_dd = dt.strftime('%Y-%m-%d')
        return yyyy_mm_dd, dt.strftime('%Y'), dt.strftime('%m'), dt.strftime('%d')


def main():
    """Main entry point."""
    try:
        processor = BatchProcessor()
        success = processor.run()
        sys.exit(0 if success else 1)
    except KeyboardInterrupt:
        logger.info("Process interrupted by user")
        sys.exit(130)
    except Exception as e:
        logger.exception(f"Fatal error: {e}")
        sys.exit(1)


if __name__ == '__main__':
    main()

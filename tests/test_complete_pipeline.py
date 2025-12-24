"""
Complete Batch Processing Integration Test
Tests the entire pipeline: S3 -> CV Processing -> JSON -> DynamoDB

Run: python tests/test_complete_pipeline.py
"""
import os
import sys
import json
import time
from pathlib import Path
from datetime import datetime

# Add project root to path
project_root = str(Path(__file__).parent.parent.resolve())
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.config import AWSConfig, ProcessingConfig
from src.config.processing_config import ProcessingConfig
from src.data import S3Manager, LocalStorageManager
from src.database import DynamoDBManager, MetricsAggregator
from src.models import DetectionModel
from src.processing import VideoProcessor, SensorAnalyzer, MetricsCalculator, LocationUtils, EventMerger
from src.processing.city_location_utils import CityLocationUtils


class TestResult:
    """Track test results"""
    def __init__(self):
        self.passed = 0
        self.failed = 0
        self.errors = []
    
    def success(self, msg):
        self.passed += 1
        print(f"   ✓ {msg}")
    
    def fail(self, msg, error=None):
        self.failed += 1
        self.errors.append((msg, error))
        print(f"   ✗ {msg}")
        if error:
            print(f"     Error: {error}")
    
    def summary(self):
        print(f"\n{'='*60}")
        print(f"TEST SUMMARY: {self.passed} passed, {self.failed} failed")
        if self.errors:
            print("\nFailed tests:")
            for msg, err in self.errors:
                print(f"  - {msg}: {err}")
        print(f"{'='*60}")
        return self.failed == 0


def test_stage1_configuration(results: TestResult):
    """Test configuration loading"""
    print("\n" + "="*60)
    print("STAGE 1: Testing Configuration")
    print("="*60)
    
    try:
        aws_config = AWSConfig.from_environment()
        results.success(f"AWS config loaded (region: {aws_config.region})")
    except Exception as e:
        results.fail("AWS config loading", str(e))
        return None, None
    
    try:
        proc_config = ProcessingConfig.from_environment()
        results.success(f"Processing config loaded")
        results.success(f"H3 congestion resolution: {proc_config.h3_resolution_congestion}")
        results.success(f"H3 damage resolution: {proc_config.h3_resolution_damage}")
        results.success(f"Geocoding provider: {proc_config.geocoding_provider}")
        results.success(f"City detection enabled: {proc_config.enable_city_detection}")
    except Exception as e:
        results.fail("Processing config loading", str(e))
        return None, None
    
    return aws_config, proc_config


def test_stage2_s3_connection(results: TestResult, aws_config: AWSConfig):
    """Test S3 connectivity and data discovery"""
    print("\n" + "="*60)
    print("STAGE 2: Testing S3 Connection")
    print("="*60)
    
    try:
        s3 = S3Manager(aws_config)
        results.success(f"S3 manager initialized (bucket: {aws_config.s3_bucket_name})")
    except Exception as e:
        results.fail("S3 manager initialization", str(e))
        return None, None, None
    
    # List dates
    try:
        dates = s3.list_dates()
        if dates:
            results.success(f"Found {len(dates)} dates in S3")
            date_str = dates[0]
            results.success(f"Using date: {date_str}")
        else:
            results.fail("No dates found in S3")
            return s3, None, None
    except Exception as e:
        results.fail("Listing dates", str(e))
        return s3, None, None
    
    # List devices
    try:
        devices = s3.list_devices(date_str)
        if devices:
            results.success(f"Found {len(devices)} devices for {date_str}")
            device_id = devices[0]
            results.success(f"Using device: {device_id}")
        else:
            results.fail("No devices found")
            return s3, date_str, None
    except Exception as e:
        results.fail("Listing devices", str(e))
        return s3, date_str, None
    
    return s3, date_str, device_id


def test_stage3_download_data(results: TestResult, s3: S3Manager, proc_config: ProcessingConfig,
                               date_str: str, device_id: str):
    """Test downloading CSV and video from S3"""
    print("\n" + "="*60)
    print("STAGE 3: Testing Data Download")
    print("="*60)
    
    storage = LocalStorageManager(proc_config)
    csv_path = None
    video_path = None
    
    # Download CSV
    try:
        csv_prefix = f"csv/{date_str}/{device_id}/"
        csv_objects = s3.list_objects(csv_prefix, extension='.csv')
        
        if csv_objects:
            csv_key = csv_objects[0]['key']
            csv_name = os.path.basename(csv_key)
            csv_path = storage.get_csv_path(date_str, device_id, csv_name)
            s3.download_file(csv_key, csv_path)
            
            if os.path.exists(csv_path):
                file_size = os.path.getsize(csv_path) / 1024
                results.success(f"CSV downloaded: {csv_name} ({file_size:.1f} KB)")
            else:
                results.fail("CSV file not found after download")
        else:
            results.fail("No CSV files found in S3")
    except Exception as e:
        results.fail("CSV download", str(e))
    
    # Download video
    try:
        video_prefix = f"videos/{date_str}/{device_id}/"
        video_objects = s3.list_objects(video_prefix, extension='.mp4')
        
        if video_objects:
            video_key = video_objects[0]['key']
            video_name = os.path.basename(video_key)
            video_path = storage.get_video_path(date_str, device_id, video_name)
            s3.download_file(video_key, video_path)
            
            if os.path.exists(video_path):
                file_size = os.path.getsize(video_path) / (1024 * 1024)
                results.success(f"Video downloaded: {video_name} ({file_size:.1f} MB)")
            else:
                results.fail("Video file not found after download")
        else:
            results.fail("No video files found in S3")
    except Exception as e:
        results.fail("Video download", str(e))
    
    return csv_path, video_path


def test_stage4_sensor_analysis(results: TestResult, proc_config: ProcessingConfig, csv_path: str):
    """Test sensor data analysis"""
    print("\n" + "="*60)
    print("STAGE 4: Testing Sensor Analysis")
    print("="*60)
    
    if not csv_path or not os.path.exists(csv_path):
        results.fail("CSV not available for analysis")
        return None
    
    try:
        sensor_analyzer = SensorAnalyzer(proc_config)
        results.success("Sensor analyzer initialized")
    except Exception as e:
        results.fail("Sensor analyzer init", str(e))
        return None
    
    try:
        csv_data = sensor_analyzer.analyze_sensor_data(csv_path)
        
        if csv_data:
            results.success("CSV data analyzed")
            
            location = csv_data.get('location', {})
            lat = location.get('lat', 0)
            lon = location.get('lon', 0)
            results.success(f"Location extracted: ({lat:.4f}, {lon:.4f})")
            
            velocity = csv_data.get('velocity_avg', 0)
            results.success(f"Velocity average: {velocity:.2f} km/h")
            
            sensor_avg = csv_data.get('sensor_averages', {})
            if sensor_avg:
                results.success(f"Sensor metrics: {len(sensor_avg)} values")
        else:
            results.fail("CSV analysis returned empty")
            return None
            
    except Exception as e:
        results.fail("CSV analysis", str(e))
        return None
    
    return csv_data


def test_stage5_city_detection(results: TestResult, proc_config: ProcessingConfig, csv_data: dict):
    """Test city detection from coordinates"""
    print("\n" + "="*60)
    print("STAGE 5: Testing City Detection")
    print("="*60)
    
    location = csv_data.get('location', {})
    lat = location.get('lat', 0)
    lon = location.get('lon', 0)
    
    if lat == 0 and lon == 0:
        results.fail("Invalid coordinates (0, 0)")
        return None, None
    
    try:
        api_key = proc_config.geocoding_api_key or proc_config.google_maps_api_key
        provider = proc_config.geocoding_provider
        
        city_utils = CityLocationUtils(api_key=api_key, provider=provider)
        results.success(f"City utils initialized (provider: {provider})")
    except Exception as e:
        results.fail("City utils init", str(e))
        return None, None
    
    try:
        city, state = city_utils.get_city_and_state(lat, lon)
        
        if city:
            results.success(f"Detected city: {city}")
            results.success(f"Detected state: {state}")
            sanitized = city_utils.get_sanitized_city_name(city)
            results.success(f"Sanitized name: {sanitized}")
            return city, state
        else:
            results.fail("City detection returned None")
            results.success(f"Using default city: {proc_config.default_city}")
            return proc_config.default_city, None
            
    except Exception as e:
        results.fail("City detection", str(e))
        return proc_config.default_city, None


def test_stage6_cv_processing(results: TestResult, proc_config: ProcessingConfig, video_path: str):
    """Test CV model processing"""
    print("\n" + "="*60)
    print("STAGE 6: Testing CV Processing")
    print("="*60)
    
    if not video_path or not os.path.exists(video_path):
        results.fail("Video not available for processing")
        return None
    
    try:
        detection_model = DetectionModel(proc_config)
        results.success("Detection model initialized")
    except Exception as e:
        results.fail("Detection model init", str(e))
        return None
    
    try:
        detection_model.load_vehicle_detection_model(proc_config.vehicle_model_path)
        results.success("Vehicle model loaded")
    except Exception as e:
        results.fail("Vehicle model loading", str(e))
    
    try:
        detection_model.load_damage_detection_model(proc_config.damage_model_path)
        results.success("Damage model loaded")
    except Exception as e:
        results.fail("Damage model loading", str(e))
    
    try:
        video_processor = VideoProcessor(proc_config)
        results.success("Video processor initialized")
    except Exception as e:
        results.fail("Video processor init", str(e))
        return None
    
    # Process frames
    frame_results = []
    try:
        video_metadata = video_processor.get_video_metadata(video_path)
        frame_area = video_metadata['width'] * video_metadata['height']
        results.success(f"Video metadata: {video_metadata['width']}x{video_metadata['height']}")
        
        frames_processed = 0
        total_vehicles = 0
        total_damage = 0
        
        for frame_batch in video_processor.extract_frames_batched(video_path, fps=4, batch_size=8):
            frames = [f for _, f in frame_batch]
            
            vehicle_results, damage_results = detection_model.detect_batch_parallel(
                frames, frame_area, use_tracking=True
            )
            
            for i, (frame_num, _) in enumerate(frame_batch):
                v_det = vehicle_results[i] if i < len(vehicle_results) else {}
                d_det = damage_results[i] if i < len(damage_results) else {}
                
                frame_results.append({
                    'frame_num': frame_num,
                    'vehicle_detections': v_det,
                    'damage_detections': d_det
                })
                
                frames_processed += 1
                total_vehicles += sum(v for k, v in v_det.items() 
                                     if isinstance(v, (int, float)) and not k.endswith('_coverage'))
                total_damage += d_det.get('potholes', 0) + d_det.get('road_cracks', 0)
            
            # Process max 20 frames for testing
            if frames_processed >= 20:
                break
        
        results.success(f"Processed {frames_processed} frames")
        results.success(f"Total vehicles detected: {int(total_vehicles)}")
        results.success(f"Total damage detections: {total_damage}")
        
        detection_model.unload_models()
        results.success("Models unloaded")
        
    except Exception as e:
        results.fail("Frame processing", str(e))
        return None
    
    return frame_results


def test_stage7_metrics_calculation(results: TestResult, proc_config: ProcessingConfig, 
                                    frame_results: list, csv_data: dict):
    """Test metrics calculation and aggregation"""
    print("\n" + "="*60)
    print("STAGE 7: Testing Metrics Calculation")
    print("="*60)
    
    if not frame_results:
        results.fail("No frame results for metrics")
        return None
    
    try:
        metrics_calc = MetricsCalculator(proc_config)
        results.success("Metrics calculator initialized")
    except Exception as e:
        results.fail("Metrics calculator init", str(e))
        return None
    
    # Aggregate frame metrics
    try:
        total_vehicle_counts = {}
        total_damage = {'potholes': 0, 'road_cracks': 0, 'barricades': 0, 'bad_road': 0}
        damage_areas = []
        
        for frame in frame_results:
            v_det = frame.get('vehicle_detections', {})
            for key, value in v_det.items():
                if isinstance(value, (int, float)) and not key.endswith('_coverage'):
                    total_vehicle_counts[key] = total_vehicle_counts.get(key, 0) + value
            
            d_det = frame.get('damage_detections', {})
            for key in total_damage:
                total_damage[key] += d_det.get(key, 0)
            if 'total_damage_area' in d_det:
                damage_areas.append(d_det['total_damage_area'])
        
        num_frames = len(frame_results)
        
        aggregated = {
            'total_detections': total_vehicle_counts,
            'total_vehicle_count_avg': sum(total_vehicle_counts.values()) / num_frames if num_frames > 0 else 0,
            'road_damage_counts': total_damage,
            'road_damage_area_avg': sum(damage_areas) / len(damage_areas) if damage_areas else 0,
            'frames_processed': num_frames
        }
        
        results.success(f"Aggregated {num_frames} frames")
        results.success(f"Vehicle classes found: {list(total_vehicle_counts.keys())}")
        
    except Exception as e:
        results.fail("Metrics aggregation", str(e))
        return None
    
    # Vehicle composition
    try:
        composition = metrics_calc.classify_vehicle_composition(total_vehicle_counts)
        
        results.success(f"Light vehicles: {composition.get('light', 0):.1f}%")
        results.success(f"Medium vehicles: {composition.get('medium', 0):.1f}%")
        results.success(f"Heavy vehicles: {composition.get('heavy', 0):.1f}%")
        
        detailed = composition.get('detailed', {})
        results.success(f"Detailed classes: {detailed}")
        
        aggregated['vehicle_composition'] = {
            'light': composition.get('light', 0),
            'medium': composition.get('medium', 0),
            'heavy': composition.get('heavy', 0)
        }
        aggregated['vehicle_detailed'] = detailed
        
    except Exception as e:
        results.fail("Vehicle composition", str(e))
    
    # Congestion level
    try:
        velocity = csv_data.get('velocity_avg', 0)
        congestion_level = metrics_calc.calculate_congestion_level(velocity)
        results.success(f"Congestion level: {congestion_level} (velocity: {velocity:.1f})")
        aggregated['congestion_level'] = congestion_level
        
    except Exception as e:
        results.fail("Congestion level calculation", str(e))
    
    return aggregated


def test_stage8_json_generation(results: TestResult, aggregated: dict, csv_data: dict, 
                                city: str, state: str):
    """Test JSON output generation"""
    print("\n" + "="*60)
    print("STAGE 8: Testing JSON Generation")
    print("="*60)
    
    location = csv_data.get('location', {})
    
    event_json = {
        'event_id': f"test_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
        'timestamp': datetime.utcnow().isoformat(),
        'location': {
            'lat': location.get('lat', 0),
            'lon': location.get('lon', 0),
            'city': city,
            'state': state or ''
        },
        'aggregated_metrics': aggregated,
        'sensor_data': {
            'sensor_averages': csv_data.get('sensor_averages', {}),
            'derived_metrics': csv_data.get('derived_metrics', {}),
            'velocity_avg': csv_data.get('velocity_avg', 0)
        }
    }
    
    try:
        json_str = json.dumps(event_json, indent=2, default=str)
        results.success(f"JSON generated ({len(json_str)} bytes)")
        
        # Validate JSON structure
        parsed = json.loads(json_str)
        results.success("JSON is valid")
        
        # Check required fields
        required = ['event_id', 'timestamp', 'location', 'aggregated_metrics']
        for field in required:
            if field in parsed:
                results.success(f"Field present: {field}")
            else:
                results.fail(f"Missing field: {field}")
        
    except Exception as e:
        results.fail("JSON generation", str(e))
        return None
    
    return event_json


def test_stage9_dynamodb_upload(results: TestResult, aws_config: AWSConfig, 
                                 proc_config: ProcessingConfig, event_json: dict, city: str):
    """Test DynamoDB upload"""
    print("\n" + "="*60)
    print("STAGE 9: Testing DynamoDB Upload")
    print("="*60)
    
    try:
        aggregator = MetricsAggregator(proc_config)
        db = DynamoDBManager(aws_config, aggregator)
        results.success("DynamoDB manager initialized")
    except Exception as e:
        results.fail("DynamoDB manager init", str(e))
        return False
    
    location = event_json.get('location', {})
    lat = location.get('lat', 0)
    lon = location.get('lon', 0)
    
    # Create location utils for H3
    location_utils = LocationUtils(proc_config)
    city_utils = CityLocationUtils()
    sanitized_city = city_utils.get_sanitized_city_name(city)
    
    # Test damage table
    damage_table = proc_config.get_damage_table_name(sanitized_city)
    hex_id_damage = location_utils.lat_lon_to_h3(lat, lon, resolution=proc_config.h3_resolution_damage)
    
    results.success(f"Damage table: {damage_table}")
    results.success(f"Damage hex (H3-{proc_config.h3_resolution_damage}): {hex_id_damage}")
    
    try:
        db.create_table_if_not_exists(damage_table, 'damage')
        results.success("Damage table created/verified")
    except Exception as e:
        results.fail("Damage table creation", str(e))
    
    # Test congestion table
    congestion_table = proc_config.get_congestion_table_name(sanitized_city)
    hex_id_congestion = location_utils.lat_lon_to_h3(lat, lon, resolution=proc_config.h3_resolution_congestion)
    
    results.success(f"Congestion table: {congestion_table}")
    results.success(f"Congestion hex (H3-{proc_config.h3_resolution_congestion}): {hex_id_congestion}")
    
    try:
        db.create_table_if_not_exists(congestion_table, 'congestion')
        results.success("Congestion table created/verified")
    except Exception as e:
        results.fail("Congestion table creation", str(e))
    
    # Prepare and upload damage data
    aggregated = event_json.get('aggregated_metrics', {})
    sensor_data = event_json.get('sensor_data', {})
    
    damage_data = {
        'sensor_metrics': sensor_data.get('sensor_averages', {}),
        'derived_metrics': sensor_data.get('derived_metrics', {}),
        'road_damage_area_avg': aggregated.get('road_damage_area_avg', 0),
        'prophet_classification': 'moderate',
        'location': location,
        'videos': ['s3://test/test_video.mp4']
    }
    
    try:
        db.update_damage_metrics(damage_table, hex_id_damage, damage_data)
        results.success("Damage metrics uploaded")
    except Exception as e:
        results.fail("Damage metrics upload", str(e))
    
    # Prepare and upload congestion data
    congestion_data = {
        'velocity_avg': sensor_data.get('velocity_avg', 0),
        'vehicle_count_avg': aggregated.get('total_vehicle_count_avg', 0),
        'vehicle_composition': aggregated.get('vehicle_composition', {}),
        'vehicle_detailed': aggregated.get('vehicle_detailed', {}),
        'road_name': 'Test Road',
        'peak_hour_flag': False,
        'congestion_level': aggregated.get('congestion_level', 'low'),
        'location': location,
        'videos': ['s3://test/test_video.mp4']
    }
    
    try:
        db.update_congestion_metrics(congestion_table, hex_id_congestion, congestion_data)
        results.success("Congestion metrics uploaded")
    except Exception as e:
        results.fail("Congestion metrics upload", str(e))
    
    # Verify upload
    try:
        item = db.get_item(damage_table, hex_id_damage)
        if item:
            results.success(f"Verified damage data (event_count: {item.get('event_count', 0)})")
        else:
            results.fail("Could not read back damage data")
    except Exception as e:
        results.fail("Damage data verification", str(e))
    
    try:
        item = db.get_item(congestion_table, hex_id_congestion)
        if item:
            results.success(f"Verified congestion data (event_count: {item.get('event_count', 0)})")
            
            # Check vehicle_detailed
            vehicle_detailed = item.get('vehicle_detailed', {})
            if vehicle_detailed:
                results.success(f"Vehicle detailed present: {list(vehicle_detailed.keys())}")
            else:
                results.fail("Vehicle detailed missing from congestion data")
        else:
            results.fail("Could not read back congestion data")
    except Exception as e:
        results.fail("Congestion data verification", str(e))
    
    return True


def cleanup(csv_path: str, video_path: str):
    """Clean up downloaded files"""
    print("\n" + "="*60)
    print("CLEANUP")
    print("="*60)
    
    for path in [csv_path, video_path]:
        if path and os.path.exists(path):
            try:
                os.remove(path)
                print(f"   Deleted: {path}")
            except:
                pass


def main():
    """Run complete integration test"""
    print("\n" + "="*60)
    print("COMPLETE BATCH PROCESSING INTEGRATION TEST")
    print("="*60)
    print(f"Started: {datetime.now().isoformat()}")
    
    results = TestResult()
    csv_path = None
    video_path = None
    
    try:
        # Stage 1: Configuration
        aws_config, proc_config = test_stage1_configuration(results)
        if not aws_config or not proc_config:
            return results.summary()
        
        # Stage 2: S3 Connection
        s3, date_str, device_id = test_stage2_s3_connection(results, aws_config)
        if not s3 or not date_str or not device_id:
            return results.summary()
        
        # Stage 3: Download Data
        csv_path, video_path = test_stage3_download_data(results, s3, proc_config, date_str, device_id)
        
        # Stage 4: Sensor Analysis
        csv_data = test_stage4_sensor_analysis(results, proc_config, csv_path)
        if not csv_data:
            csv_data = {'location': {'lat': 0, 'lon': 0}, 'velocity_avg': 0}
        
        # Stage 5: City Detection
        city, state = test_stage5_city_detection(results, proc_config, csv_data)
        if not city:
            city = proc_config.default_city
        
        # Stage 6: CV Processing
        frame_results = test_stage6_cv_processing(results, proc_config, video_path)
        
        # Stage 7: Metrics Calculation
        aggregated = None
        if frame_results:
            aggregated = test_stage7_metrics_calculation(results, proc_config, frame_results, csv_data)
        else:
            # Use dummy data if no frames
            aggregated = {
                'total_detections': {},
                'total_vehicle_count_avg': 0,
                'road_damage_counts': {},
                'road_damage_area_avg': 0,
                'vehicle_composition': {'light': 0, 'medium': 0, 'heavy': 0},
                'vehicle_detailed': {},
                'congestion_level': 'low'
            }
        
        # Stage 8: JSON Generation
        event_json = test_stage8_json_generation(results, aggregated, csv_data, city, state)
        
        # Stage 9: DynamoDB Upload
        if event_json:
            test_stage9_dynamodb_upload(results, aws_config, proc_config, event_json, city)
        
    except KeyboardInterrupt:
        print("\n\nTest interrupted by user")
    except Exception as e:
        results.fail("Unexpected error", str(e))
        import traceback
        traceback.print_exc()
    finally:
        cleanup(csv_path, video_path)
    
    return results.summary()


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)

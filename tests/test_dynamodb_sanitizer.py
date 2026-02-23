"""
Tests for DynamoDB sanitizer and DynamoDBManager helpers.
All tests run offline — no AWS calls (DynamoDB interactions are mocked).
"""

import math
import sys
from pathlib import Path
from decimal import Decimal
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

PROJECT_ROOT = str(Path(__file__).parent.parent.resolve())
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.database.dynamodb_manager import sanitize_for_dynamodb


# ===========================================================================
# sanitize_for_dynamodb
# ===========================================================================

class TestSanitizeForDynamoDB:

    # --- Scalars ---------------------------------------------------------

    def test_normal_float(self):
        assert sanitize_for_dynamodb(3.14) == 3.14

    def test_nan_to_zero(self):
        assert sanitize_for_dynamodb(float('nan')) == 0.0

    def test_inf_to_zero(self):
        assert sanitize_for_dynamodb(float('inf')) == 0.0
        assert sanitize_for_dynamodb(float('-inf')) == 0.0

    def test_integer_passthrough(self):
        assert sanitize_for_dynamodb(42) == 42

    def test_string_passthrough(self):
        assert sanitize_for_dynamodb("hello") == "hello"

    def test_empty_string_to_placeholder(self):
        assert sanitize_for_dynamodb("") == "-"

    def test_bool_passthrough(self):
        assert sanitize_for_dynamodb(True) is True

    # --- Numpy types -----------------------------------------------------

    def test_numpy_float64(self):
        result = sanitize_for_dynamodb(np.float64(3.14))
        assert isinstance(result, float)
        assert result == pytest.approx(3.14)

    def test_numpy_float_nan(self):
        assert sanitize_for_dynamodb(np.float64('nan')) == 0.0

    def test_numpy_int32(self):
        result = sanitize_for_dynamodb(np.int32(7))
        assert isinstance(result, float)  # Converted via np.floating/integer → float
        assert result == 7.0

    def test_numpy_bool(self):
        result = sanitize_for_dynamodb(np.bool_(True))
        assert result is True
        assert isinstance(result, bool)

    def test_numpy_array(self):
        arr = np.array([1.0, float('nan'), 3.0])
        result = sanitize_for_dynamodb(arr)
        assert isinstance(result, list)
        assert result[1] == 0.0  # NaN replaced

    # --- Containers -------------------------------------------------------

    def test_dict_removes_none(self):
        d = {'a': 1, 'b': None, 'c': 'hello'}
        result = sanitize_for_dynamodb(d)
        assert 'b' not in result
        assert result['a'] == 1

    def test_dict_replaces_empty_strings(self):
        d = {'name': '', 'city': 'Mumbai'}
        result = sanitize_for_dynamodb(d)
        assert result['name'] == '-'
        assert result['city'] == 'Mumbai'

    def test_nested_dict(self):
        d = {
            'metrics': {
                'value': float('nan'),
                'label': '',
                'sub': {'x': None, 'y': 5},
            }
        }
        result = sanitize_for_dynamodb(d)
        assert result['metrics']['value'] == 0.0
        assert result['metrics']['label'] == '-'
        assert 'x' not in result['metrics']['sub']
        assert result['metrics']['sub']['y'] == 5

    def test_list_of_mixed(self):
        lst = [1.0, float('nan'), "hello", "", None, np.float64(2.5)]
        result = sanitize_for_dynamodb(lst)
        assert result[1] == 0.0
        assert result[3] == '-'
        # None stays in list (only removed from dict values)
        assert None in result

    def test_tuple_sanitized(self):
        t = (1.0, float('inf'), "ok")
        result = sanitize_for_dynamodb(t)
        assert isinstance(result, tuple)
        assert result[1] == 0.0

    # --- Real-world shapes ------------------------------------------------

    def test_damage_item_shape(self):
        """Simulate a damage item as it would be sent to DynamoDB."""
        item = {
            'hex_id': '8c2a306638701ff',
            'sensor_metrics': {
                'acc_x_avg': np.float64(0.123),
                'acc_y_avg': float('nan'),
                'acc_z_avg': np.float64('inf'),
            },
            'derived_metrics': {
                'roughness_index': 5.2,
                'ride_comfort_score': 72.0,
            },
            'road_damage_area_avg': np.float32(0.015),
            'location': {'lat': 28.6139, 'lon': 77.209, 'road_name': ''},
            'last_5_videos': ['vid1.mp4', 'vid2.mp4'],
        }
        result = sanitize_for_dynamodb(item)

        assert result['sensor_metrics']['acc_y_avg'] == 0.0
        assert result['sensor_metrics']['acc_z_avg'] == 0.0
        assert isinstance(result['road_damage_area_avg'], float)
        assert result['location']['road_name'] == '-'

    def test_congestion_item_shape(self):
        """Simulate a congestion item."""
        item = {
            'hex_id': '8c2a306638701ff',
            'velocity_avg': 35.2,
            'vehicle_count_avg': 12,
            'vehicle_composition': {'light': np.float64(0.6), 'medium': 0.3, 'heavy': np.float64('nan')},
            'vehicle_detailed': {
                'car': np.int32(5),
                'bus': np.int64(2),
                'motorcycle': 3,
            },
            'road_name': '',
            'peak_hour_flag': np.bool_(True),
            'congestion_level': None,
        }
        result = sanitize_for_dynamodb(item)
        assert result['vehicle_composition']['heavy'] == 0.0
        assert result['road_name'] == '-'
        assert result['peak_hour_flag'] is True
        assert 'congestion_level' not in result  # None removed


# ===========================================================================
# DynamoDBManager (mocked)
# ===========================================================================

class TestDynamoDBManagerMocked:
    """Test DynamoDBManager methods with mocked boto3."""

    @pytest.fixture
    def mock_manager(self):
        with patch('src.database.dynamodb_manager.AWSConfig') as mock_aws:
            # Create a mock AWSConfig
            aws = MagicMock()
            aws.get_dynamodb_resource.return_value = MagicMock()
            aws.get_dynamodb_client.return_value = MagicMock()

            from src.config.processing_config import ProcessingConfig
            from src.database.aggregator import MetricsAggregator
            from src.database.dynamodb_manager import DynamoDBManager

            aggregator = MetricsAggregator(ProcessingConfig())
            manager = DynamoDBManager(aws, aggregator)
            return manager

    def test_put_item_sanitizes(self, mock_manager):
        """put_item should sanitize NaN/empty before writing."""
        mock_table = MagicMock()
        mock_manager.dynamodb.Table.return_value = mock_table

        item = {'hex_id': 'abc', 'value': float('nan'), 'name': ''}
        mock_manager.put_item('test_table', item)

        # Check what was written
        call_args = mock_table.put_item.call_args
        written_item = call_args[1]['Item'] if 'Item' in call_args[1] else call_args[0][0]
        assert written_item['value'] == 0.0
        assert written_item['name'] == '-'

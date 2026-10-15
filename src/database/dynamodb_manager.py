"""
DynamoDB manager for CRUD operations.
"""

import math
import sys
from decimal import Decimal, InvalidOperation
import numpy as np
from pathlib import Path as _Path
from typing import Dict, Any, Optional, List
from botocore.exceptions import ClientError

_project_root = str(_Path(__file__).parent.parent.parent.resolve())
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from src.config.aws_config import AWSConfig
from src.utils.retry import retry_dynamodb_operation
from src.utils.logger import get_logger
from .schema import TableSchema
from .aggregator import MetricsAggregator

logger = get_logger(__name__)


def sanitize_for_dynamodb(obj: Any) -> Any:
    """
    Recursively sanitize data for DynamoDB.
    - Replaces NaN and Infinity with 0.0
    - Converts numpy types to Python native types
    - Replaces empty strings in values with placeholder (DynamoDB rejects empty string attrs)
    - Removes None values from dicts (DynamoDB doesn't accept None for non-key attrs)
    """
    # Handle numpy scalar types first
    if isinstance(obj, (np.floating, np.integer)):
        obj = float(obj)

    if isinstance(obj, Decimal):
        return obj  # already safe for DynamoDB
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return Decimal('0')
        try:
            return Decimal(str(obj))
        except InvalidOperation:
            return Decimal('0')
    elif isinstance(obj, np.bool_):
        return bool(obj)
    elif isinstance(obj, np.ndarray):
        return [sanitize_for_dynamodb(item) for item in obj.tolist()]
    elif isinstance(obj, dict):
        sanitized = {}
        for k, v in obj.items():
            sv = sanitize_for_dynamodb(v)
            # DynamoDB doesn't accept None as attribute values — skip them
            if sv is None:
                continue
            # DynamoDB doesn't accept empty strings as attribute values
            if isinstance(sv, str) and sv == '':
                sv = '-'
            sanitized[k] = sv
        return sanitized
    elif isinstance(obj, list):
        return [sanitize_for_dynamodb(item) for item in obj]
    elif isinstance(obj, tuple):
        return tuple(sanitize_for_dynamodb(item) for item in obj)
    elif isinstance(obj, str) and obj == '':
        return '-'
    return obj


class DynamoDBManager:
    """Manages DynamoDB operations for metrics storage."""
    
    def __init__(self, aws_config: AWSConfig, aggregator: MetricsAggregator):
        """
        Initialize DynamoDBManager.
        
        Args:
            aws_config: AWS configuration
            aggregator: Metrics aggregator
        """
        self.config = aws_config
        self.aggregator = aggregator
        self.dynamodb = aws_config.get_dynamodb_resource()
        self.dynamodb_client = aws_config.get_dynamodb_client()
        logger.info("DynamoDBManager initialized")
    
    @retry_dynamodb_operation
    def create_table_if_not_exists(self, table_name: str, table_type: str) -> bool:
        """
        Create DynamoDB table if it doesn't exist.
        
        Args:
            table_name: Table name
            table_type: 'damage', 'congestion', 'processed_videos', 'patrol_events', 'device_days' or 'coverage'
            
        Returns:
            True if table exists or was created
        """
        try:
            # Check if table exists
            self.dynamodb_client.describe_table(TableName=table_name)
            logger.info(f"Table {table_name} already exists")
            return True
        except ClientError as e:
            if e.response['Error']['Code'] == 'ResourceNotFoundException':
                # Create table
                logger.info(f"Creating table: {table_name}")
                
                if table_type == 'damage':
                    schema = TableSchema.get_damage_table_schema(table_name)
                elif table_type == 'congestion':
                    schema = TableSchema.get_congestion_table_schema(table_name)
                elif table_type == 'processed_videos':
                    schema = TableSchema.get_processed_videos_table_schema(table_name)
                elif table_type == 'patrol_events':
                    schema = TableSchema.get_patrol_events_table_schema(table_name)
                elif table_type == 'device_days':
                    schema = TableSchema.get_device_days_table_schema(table_name)
                elif table_type == 'coverage':
                    schema = TableSchema.get_coverage_table_schema(table_name)
                else:
                    raise ValueError(f"Invalid table type: {table_type}")
                
                self.dynamodb_client.create_table(**schema)
                
                # Wait for table to be created
                waiter = self.dynamodb_client.get_waiter('table_exists')
                waiter.wait(TableName=table_name)
                
                logger.info(f"Table {table_name} created successfully")
                return True
            else:
                raise
    
    @retry_dynamodb_operation
    def get_item(self, table_name: str, hex_id: str) -> Optional[Dict[str, Any]]:
        """
        Get item from DynamoDB table.
        
        Args:
            table_name: Table name
            hex_id: H3 hexagon ID (partition key)
            
        Returns:
            Item dictionary or None if not found
        """
        try:
            table = self.dynamodb.Table(table_name)
            response = table.get_item(Key={'hex_id': hex_id})
            
            if 'Item' in response:
                return response['Item']
            return None
            
        except ClientError as e:
            if e.response['Error']['Code'] == 'ResourceNotFoundException':
                logger.warning(f"Table {table_name} not found")
                return None
            raise
    
    @retry_dynamodb_operation
    def put_item(self, table_name: str, item: Dict[str, Any]) -> bool:
        """
        Put item into DynamoDB table.
        
        Args:
            table_name: Table name
            item: Item to put
            
        Returns:
            True if successful
        """
        # Sanitize item to remove NaN/Infinity values
        sanitized_item = sanitize_for_dynamodb(item)
        table = self.dynamodb.Table(table_name)
        table.put_item(Item=sanitized_item)
        logger.debug(f"Put item in {table_name}: hex_id={item['hex_id']}")
        return True
    
    @retry_dynamodb_operation
    def update_damage_metrics(
        self,
        table_name: str,
        hex_id: str,
        data: Dict[str, Any]
    ) -> bool:
        """
        Update or create damage metrics item with aggregation.
        
        Args:
            table_name: Table name
            hex_id: H3 hexagon ID
            data: New data to aggregate
            
        Returns:
            True if successful
        """
        # Sanitize input data first
        data = sanitize_for_dynamodb(data)
        
        # Get existing item
        existing_item = self.get_item(table_name, hex_id)
        
        if existing_item:
            # Aggregate with existing data
            updated_item = self.aggregator.aggregate_damage_metrics(existing_item, data)
        else:
            # Create new item
            updated_item = self.aggregator.create_new_damage_item(hex_id, data)
        
        # Sanitize again after aggregation (in case aggregator introduces NaN)
        updated_item = sanitize_for_dynamodb(updated_item)
        
        # Put updated item
        return self.put_item(table_name, updated_item)
    
    @retry_dynamodb_operation
    def update_congestion_metrics(
        self,
        table_name: str,
        hex_id: str,
        data: Dict[str, Any]
    ) -> bool:
        """
        Update or create congestion metrics item with aggregation.
        
        Args:
            table_name: Table name
            hex_id: H3 hexagon ID
            data: New data to aggregate
            
        Returns:
            True if successful
        """
        # Sanitize input data first
        data = sanitize_for_dynamodb(data)
        
        # Get existing item
        existing_item = self.get_item(table_name, hex_id)
        
        if existing_item:
            # Aggregate with existing data
            updated_item = self.aggregator.aggregate_congestion_metrics(existing_item, data)
        else:
            # Create new item
            updated_item = self.aggregator.create_new_congestion_item(hex_id, data)
        
        # Sanitize again after aggregation
        updated_item = sanitize_for_dynamodb(updated_item)
        
        # Put updated item
        return self.put_item(table_name, updated_item)
    
    @retry_dynamodb_operation
    def batch_write_items(
        self,
        table_name: str,
        items: list
    ) -> bool:
        """
        Batch write items to DynamoDB table.
        
        Args:
            table_name: Table name
            items: List of items to write
            
        Returns:
            True if successful
        """
        if not items:
            return True
        
        table = self.dynamodb.Table(table_name)
        
        # DynamoDB batch_write_item has a limit of 25 items
        batch_size = 25
        
        with table.batch_writer() as batch:
            for i, item in enumerate(items):
                batch.put_item(Item=item)
                
                if (i + 1) % batch_size == 0:
                    logger.debug(f"Batch wrote {i + 1} items to {table_name}")
        
        logger.info(f"Batch wrote {len(items)} items to {table_name}")
        return True
    
    @retry_dynamodb_operation
    def scan_table(
        self,
        table_name: str,
        filter_expression: Optional[str] = None
    ) -> list:
        """
        Scan entire table (use with caution).
        
        Args:
            table_name: Table name
            filter_expression: Optional filter expression
            
        Returns:
            List of items
        """
        table = self.dynamodb.Table(table_name)
        items = []
        
        scan_kwargs = {}
        if filter_expression:
            scan_kwargs['FilterExpression'] = filter_expression
        
        try:
            response = table.scan(**scan_kwargs)
            items.extend(response.get('Items', []))
            
            # Handle pagination
            while 'LastEvaluatedKey' in response:
                scan_kwargs['ExclusiveStartKey'] = response['LastEvaluatedKey']
                response = table.scan(**scan_kwargs)
                items.extend(response.get('Items', []))
            
            logger.info(f"Scanned {len(items)} items from {table_name}")
            return items
            
        except ClientError as e:
            logger.error(f"Error scanning table {table_name}: {e}")
            raise
    
    def delete_table(self, table_name: str) -> bool:
        """
        Deleting tables is disabled: the pipeline must never remove data.
        
        Args:
            table_name: Table name
            
        Returns:
            Always False
        """
        logger.error(f"Refusing to delete table {table_name}: table deletes are disabled")
        return False
    
    @retry_dynamodb_operation
    def is_video_processed(self, table_name: str, device_id: str, date_str: str, video_name: str) -> bool:
        """
        Check if a video has been processed.
        
        Args:
            table_name: Processed videos table name
            device_id: Device ID
            date_str: Date string (dd-mm-yyyy)
            video_name: Video filename
            
        Returns:
            True if video has been processed
        """
        try:
            # Key format: device_id#video_name (date is already in the filename)
            video_key = f"{device_id}#{video_name}"
            table = self.dynamodb.Table(table_name)
            response = table.get_item(
                Key={
                    'device_id': device_id,
                    'video_key': video_key
                }
            )
            return 'Item' in response
        except ClientError as e:
            if e.response['Error']['Code'] == 'ResourceNotFoundException':
                logger.warning(f"Table {table_name} not found")
                return False
            logger.error(f"Error checking processed video: {e}")
            return False
    
    @retry_dynamodb_operation
    def mark_video_processed(self, table_name: str, device_id: str, date_str: str, video_name: str, status: str = 'processed', report_data: Optional[Dict[str, Any]] = None) -> bool:
        """
        Mark a video as processed or skipped, optionally enriching the item
        with a full per-video report (road condition, damage, sensor metrics, etc.).
        
        Args:
            table_name: Processed videos table name
            device_id: Device ID
            date_str: Date string (dd-mm-yyyy)
            video_name: Video filename
            status: 'processed' or 'skipped' - skipped videos can be retried later
            report_data: Optional dict of per-video metrics to store alongside status
            
        Returns:
            True if successful
        """
        try:
            from datetime import datetime
            # Key format: device_id#video_name (date is already in the filename)
            video_key = f"{device_id}#{video_name}"
            table = self.dynamodb.Table(table_name)
            
            item = {
                'device_id': device_id,
                'video_key': video_key,
                'date': date_str,
                'video_name': video_name,
                'status': status,  # 'processed' or 'skipped'
                'processed_at': datetime.utcnow().isoformat(),
                'ttl': int((datetime.utcnow().timestamp()) + (365 * 24 * 60 * 60))  # 1 year TTL
            }
            
            # Merge per-video report data if provided
            if report_data:
                item.update(report_data)
            
            table.put_item(Item=sanitize_for_dynamodb(item))
            logger.debug(f"Marked video {status}: {device_id}/{video_key}")
            return True
        except ClientError as e:
            logger.error(f"Error marking video {status}: {e}")
            return False
    
    @retry_dynamodb_operation
    def mark_video_skipped(self, table_name: str, device_id: str, date_str: str, video_name: str, reason: str = '') -> bool:
        """
        Mark a video as skipped (can be retried later).
        
        Args:
            table_name: Processed videos table name
            device_id: Device ID
            date_str: Date string (dd-mm-yyyy)
            video_name: Video filename
            reason: Reason for skipping
            
        Returns:
            True if successful
        """
        try:
            from datetime import datetime
            video_key = f"{device_id}#{video_name}"
            table = self.dynamodb.Table(table_name)
            
            item = {
                'device_id': device_id,
                'video_key': video_key,
                'date': date_str,
                'video_name': video_name,
                'status': 'skipped',
                'skip_reason': reason,
                'skipped_at': datetime.utcnow().isoformat(),
                'ttl': int((datetime.utcnow().timestamp()) + (30 * 24 * 60 * 60))  # 30 day TTL for skipped (shorter)
            }
            
            table.put_item(Item=item)
            logger.info(f"Marked video skipped: {device_id}/{video_name} - {reason}")
            return True
        except ClientError as e:
            logger.error(f"Error marking video skipped: {e}")
            return False
    
    @retry_dynamodb_operation
    def get_processed_videos_for_device(self, table_name: str, device_id: str, date_str: str, include_skipped: bool = False) -> list:
        """
        Get list of processed video names for a device on a specific date.
        
        Args:
            table_name: Processed videos table name
            device_id: Device ID
            date_str: Date string (dd-mm-yyyy)
            include_skipped: If True, include skipped videos. If False, only return successfully processed.
            
        Returns:
            List of processed video names
        """
        try:
            table = self.dynamodb.Table(table_name)
            # Fetch all processed videos for this device (date is in filename, so no extra prefix needed)
            response = table.query(
                KeyConditionExpression='device_id = :device_id AND begins_with(video_key, :prefix)',
                ExpressionAttributeValues={
                    ':device_id': device_id,
                    ':prefix': f"{device_id}#"
                }
            )
            
            items = response.get('Items', [])
            # Filter by status - only return 'processed' by default (not 'skipped')
            # Skipped videos should be retried
            if include_skipped:
                video_names = [item['video_name'] for item in items if 'video_name' in item]
            else:
                video_names = [
                    item['video_name'] for item in items 
                    if 'video_name' in item and item.get('status', 'processed') == 'processed'
                ]
            return video_names
        except ClientError as e:
            if e.response['Error']['Code'] == 'ResourceNotFoundException':
                logger.warning(f"Table {table_name} not found")
                return []
            logger.error(f"Error getting processed videos: {e}")
            return []

    # ------------------------------------------------------------------
    # AI Patrol / capture-day helpers
    # ------------------------------------------------------------------

    @retry_dynamodb_operation
    def query_partition(self, table_name: str, key_name: str, key_value: str,
                        sort_prefix: Optional[tuple] = None) -> List[Dict[str, Any]]:
        """
        All items of one partition (paginated), optionally only sort keys starting with a prefix.

        Args:
            table_name: Table name
            key_name: Partition key attribute name
            key_value: Partition key value
            sort_prefix: Optional (sort key name, prefix)

        Returns:
            List of items ([] if the table does not exist yet)
        """
        from boto3.dynamodb.conditions import Key
        table = self.dynamodb.Table(table_name)
        cond = Key(key_name).eq(key_value)
        if sort_prefix:
            cond = cond & Key(sort_prefix[0]).begins_with(sort_prefix[1])
        items: List[Dict[str, Any]] = []
        kwargs = {'KeyConditionExpression': cond}
        try:
            while True:
                resp = table.query(**kwargs)
                items.extend(resp.get('Items', []))
                if 'LastEvaluatedKey' not in resp:
                    return items
                kwargs['ExclusiveStartKey'] = resp['LastEvaluatedKey']
        except ClientError as e:
            if e.response['Error']['Code'] == 'ResourceNotFoundException':
                return []
            raise

    @retry_dynamodb_operation
    def put_plain_item(self, table_name: str, item: Dict[str, Any]) -> bool:
        """Sanitize and put one item (any key schema)."""
        self.dynamodb.Table(table_name).put_item(Item=sanitize_for_dynamodb(item))
        return True

    @retry_dynamodb_operation
    def batch_get(self, table_name: str, keys: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """BatchGetItem in chunks of 100, retrying unprocessed keys."""
        out: List[Dict[str, Any]] = []
        for i in range(0, len(keys), 100):
            request = {table_name: {'Keys': keys[i:i + 100]}}
            while request:
                resp = self.dynamodb.batch_get_item(RequestItems=request)
                out.extend(resp.get('Responses', {}).get(table_name, []))
                request = resp.get('UnprocessedKeys') or None
        return out

    def batch_put_sanitized(self, table_name: str, items: List[Dict[str, Any]]) -> bool:
        """Sanitize then batch-write items."""
        return self.batch_write_items(table_name, [sanitize_for_dynamodb(i) for i in items])

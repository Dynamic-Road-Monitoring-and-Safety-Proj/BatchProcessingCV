"""
S3 operations manager with retry logic.
"""

import os
import sys
from pathlib import Path as _Path
from typing import List, Dict, Any, Optional
import re
from botocore.exceptions import ClientError

_project_root = str(_Path(__file__).parent.parent.parent.resolve())
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from src.config.aws_config import AWSConfig
from src.utils.retry import retry_s3_operation
from src.utils.logger import get_logger

logger = get_logger(__name__)

_LEGACY_DATE_RE = re.compile(r'^\d{2}-\d{2}-\d{4}$')


class S3Manager:
    """Manages all S3 operations for the batch processing pipeline."""
    
    def __init__(self, aws_config: AWSConfig):
        """
        Initialize S3Manager.
        
        Args:
            aws_config: AWS configuration
        """
        self.config = aws_config
        self.bucket_name = aws_config.s3_bucket_name
        self.s3_client = aws_config.get_s3_client()
        self.s3_resource = aws_config.get_s3_resource()
        logger.info(f"S3Manager initialized for bucket: {self.bucket_name}")
    
    @retry_s3_operation
    def list_prefixes(self, prefix: str, delimiter: str = '/') -> List[str]:
        """
        List all 'directories' under a given prefix.
        
        Args:
            prefix: S3 prefix to list
            delimiter: Delimiter for directory structure
            
        Returns:
            List of prefix strings
        """
        prefixes = []
        paginator = self.s3_client.get_paginator('list_objects_v2')
        
        for page in paginator.paginate(
            Bucket=self.bucket_name,
            Prefix=prefix,
            Delimiter=delimiter
        ):
            for common_prefix in page.get('CommonPrefixes', []):
                prefixes.append(common_prefix['Prefix'])
        
        logger.debug(f"Found {len(prefixes)} prefixes under {prefix}")
        return prefixes
    
    @retry_s3_operation
    def list_objects(self, prefix: str, extension: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        List all objects under a given prefix.
        
        Args:
            prefix: S3 prefix to list
            extension: Optional file extension filter (e.g., '.mp4')
            
        Returns:
            List of object metadata dicts
        """
        objects = []
        paginator = self.s3_client.get_paginator('list_objects_v2')
        
        for page in paginator.paginate(Bucket=self.bucket_name, Prefix=prefix):
            for obj in page.get('Contents', []):
                key = obj['Key']
                if extension is None or key.lower().endswith(extension.lower()):
                    objects.append({
                        'key': key,
                        'size': obj['Size'],
                        'last_modified': obj['LastModified'],
                        'name': os.path.basename(key)
                    })
        
        logger.debug(f"Found {len(objects)} objects under {prefix}")
        return objects
    
    @retry_s3_operation
    def object_exists(self, key: str) -> bool:
        """
        Check if an object exists in S3.
        
        Args:
            key: S3 object key
            
        Returns:
            True if object exists
        """
        try:
            self.s3_client.head_object(Bucket=self.bucket_name, Key=key)
            return True
        except ClientError as e:
            if e.response['Error']['Code'] == '404':
                return False
            raise
    
    @retry_s3_operation
    def download_file(self, key: str, local_path: str) -> str:
        """
        Download a file from S3 to local path.
        
        Args:
            key: S3 object key
            local_path: Local file path
            
        Returns:
            Local file path
        """
        os.makedirs(os.path.dirname(local_path), exist_ok=True)
        self.s3_client.download_file(self.bucket_name, key, local_path)
        logger.info(f"Downloaded: s3://{self.bucket_name}/{key} -> {local_path}")
        return local_path
    
    @retry_s3_operation
    def upload_file(self, local_path: str, key: str) -> str:
        """
        Upload a file from local path to S3.
        
        Args:
            local_path: Local file path
            key: S3 object key
            
        Returns:
            S3 URI
        """
        self.s3_client.upload_file(local_path, self.bucket_name, key)
        s3_uri = f"s3://{self.bucket_name}/{key}"
        logger.info(f"Uploaded: {local_path} -> {s3_uri}")
        return s3_uri
    
    @retry_s3_operation
    def upload_json(self, data: dict, key: str) -> str:
        """
        Upload JSON data directly to S3.
        
        Args:
            data: Dictionary to upload as JSON
            key: S3 object key
            
        Returns:
            S3 URI
        """
        import json
        json_str = json.dumps(data, indent=2, default=str)
        self.s3_client.put_object(
            Bucket=self.bucket_name,
            Key=key,
            Body=json_str.encode('utf-8'),
            ContentType='application/json'
        )
        s3_uri = f"s3://{self.bucket_name}/{key}"
        logger.info(f"Uploaded JSON to: {s3_uri}")
        return s3_uri
    
    @retry_s3_operation
    def download_json(self, key: str) -> Optional[dict]:
        """
        Download and parse JSON from S3.
        
        Args:
            key: S3 object key
            
        Returns:
            Parsed JSON dictionary or None if not found
        """
        import json
        try:
            response = self.s3_client.get_object(Bucket=self.bucket_name, Key=key)
            content = response['Body'].read().decode('utf-8')
            return json.loads(content)
        except ClientError as e:
            if e.response['Error']['Code'] == 'NoSuchKey':
                logger.debug(f"JSON not found: {key}")
                return None
            raise
    
    def delete_object(self, key: str) -> bool:
        """
        Deleting from S3 is disabled: the pipeline must never remove uploads.

        Kept as a refusing stub so any old caller fails loudly instead of
        deleting data.

        Args:
            key: S3 object key

        Returns:
            Always False
        """
        logger.error(f"Refusing to delete s3://{self.bucket_name}/{key}: S3 deletes are disabled")
        return False
    
    def get_s3_uri(self, key: str) -> str:
        """
        Get S3 URI for a key.
        
        Args:
            key: S3 object key
            
        Returns:
            S3 URI string
        """
        return f"s3://{self.bucket_name}/{key}"
    
    def list_dates(self, videos_prefix: str = 'videos/', csv_prefix: str = 'csv/') -> List[str]:
        """
        List all dates that exist in BOTH videos and csv prefixes.
        
        Args:
            videos_prefix: Prefix for video files
            csv_prefix: Prefix for CSV files
            
        Returns:
            List of date strings in dd-mm-yyyy format
        """
        video_prefixes = self.list_prefixes(videos_prefix)
        video_dates = set()
        for prefix in video_prefixes:
            date_part = prefix.replace(videos_prefix, '').rstrip('/')
            if date_part:
                video_dates.add(date_part)
        
        csv_prefixes = self.list_prefixes(csv_prefix)
        csv_dates = set()
        for prefix in csv_prefixes:
            date_part = prefix.replace(csv_prefix, '').rstrip('/')
            if date_part:
                csv_dates.add(date_part)
        
        # Only the legacy dd-mm-yyyy folders belong to this path. The newer
        # capture-day layout (dt=YYYY-MM-DD/device=...) is handled by the
        # Patrol path (src/patrol_processor.py) and must not be read here.
        valid_dates = sorted(d for d in video_dates & csv_dates if _LEGACY_DATE_RE.match(d))
        logger.info(f"Found {len(valid_dates)} valid dates with both videos and CSVs")
        return valid_dates
    
    def list_devices(self, date_str: str, videos_prefix: str = 'videos/', 
                     csv_prefix: str = 'csv/') -> List[str]:
        """
        List all device_ids that exist in BOTH videos and csv for a given date.
        
        Args:
            date_str: Date string in dd-mm-yyyy format
            videos_prefix: Prefix for video files
            csv_prefix: Prefix for CSV files
            
        Returns:
            List of device IDs
        """
        video_prefix = f"{videos_prefix}{date_str}/"
        csv_prefix_full = f"{csv_prefix}{date_str}/"
        
        video_device_prefixes = self.list_prefixes(video_prefix)
        video_devices = set()
        for prefix in video_device_prefixes:
            device_id = prefix.replace(video_prefix, '').rstrip('/')
            if device_id:
                video_devices.add(device_id)
        
        csv_device_prefixes = self.list_prefixes(csv_prefix_full)
        csv_devices = set()
        for prefix in csv_device_prefixes:
            device_id = prefix.replace(csv_prefix_full, '').rstrip('/')
            if device_id:
                csv_devices.add(device_id)
        
        valid_devices = sorted(video_devices & csv_devices)
        logger.info(f"Found {len(valid_devices)} valid devices for date {date_str}")
        return valid_devices

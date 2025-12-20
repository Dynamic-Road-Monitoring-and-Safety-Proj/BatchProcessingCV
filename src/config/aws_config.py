"""
AWS configuration and credentials management.
"""

import os
from pathlib import Path
from dataclasses import dataclass
from typing import Optional

import boto3
from botocore.config import Config

# Auto-load .env file if it exists
try:
    from dotenv import load_dotenv
    # Load from project root (2 levels up from this file)
    env_path = Path(__file__).parent.parent.parent / '.env'
    if env_path.exists():
        load_dotenv(env_path)
except ImportError:
    pass  # python-dotenv not installed, skip

# Ensure project root is on path for absolute imports
import sys
from pathlib import Path as _Path
_project_root = str(_Path(__file__).parent.parent.parent.resolve())
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from src.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class AWSConfig:
    """AWS configuration settings."""
    
    # S3 Configuration
    s3_bucket_name: str
    s3_region: str = 'ap-south-1'
    
    # DynamoDB Configuration
    dynamodb_region: str = 'ap-south-1'
    # Optional table prefix (kept here for backward compatibility)
    table_prefix: str = ''
    
    # IAM Role (no explicit credentials needed)
    use_iam_role: bool = True
    
    # Retry configuration
    max_retry_attempts: int = 3
    
    # Timeout configuration
    connect_timeout: int = 60
    read_timeout: int = 300
    
    @classmethod
    def from_environment(cls) -> 'AWSConfig':
        """
        Create configuration from environment variables.
        
        Returns:
            AWSConfig instance
        """
        s3_bucket_name = os.environ.get('S3_BUCKET_NAME')
        if not s3_bucket_name:
            raise ValueError("S3_BUCKET_NAME environment variable is required")
        
        inst = cls(
            s3_bucket_name=s3_bucket_name,
            # Default to ap-south-1 so we align with the rdcm.s3 bucket unless overridden
            s3_region=os.environ.get('AWS_REGION', 'ap-south-1'),
            dynamodb_region=os.environ.get('AWS_REGION', 'ap-south-1'),
            use_iam_role=os.environ.get('USE_IAM_ROLE', 'true').lower() == 'true',
            max_retry_attempts=int(os.environ.get('MAX_RETRY_ATTEMPTS', '3')),
            connect_timeout=int(os.environ.get('CONNECT_TIMEOUT', '60')),
            read_timeout=int(os.environ.get('READ_TIMEOUT', '300')),
            table_prefix=os.environ.get('TABLE_PREFIX', ''),
        )
        # Backwards-compatible alias expected by some test scripts
        setattr(inst, 'region', inst.s3_region)
        return inst
    
    def get_boto_config(self) -> Config:
        """
        Get boto3 configuration.
        
        Returns:
            Boto3 Config object
        """
        return Config(
            retries={
                'max_attempts': self.max_retry_attempts,
                'mode': 'adaptive'
            },
            connect_timeout=self.connect_timeout,
            read_timeout=self.read_timeout,
            max_pool_connections=50
        )
    
    def get_s3_client(self):
        """
        Create S3 client with IAM role authentication.
        
        Returns:
            boto3 S3 client
        """
        logger.info(f"Creating S3 client for bucket: {self.s3_bucket_name}")
        return boto3.client(
            's3',
            region_name=self.s3_region,
            config=self.get_boto_config()
        )
    
    def get_s3_resource(self):
        """
        Create S3 resource with IAM role authentication.
        
        Returns:
            boto3 S3 resource
        """
        return boto3.resource(
            's3',
            region_name=self.s3_region,
            config=self.get_boto_config()
        )
    
    def get_dynamodb_client(self):
        """
        Create DynamoDB client with IAM role authentication.
        
        Returns:
            boto3 DynamoDB client
        """
        logger.info("Creating DynamoDB client")
        return boto3.client(
            'dynamodb',
            region_name=self.dynamodb_region,
            config=self.get_boto_config()
        )
    
    def get_dynamodb_resource(self):
        """
        Create DynamoDB resource with IAM role authentication.
        
        Returns:
            boto3 DynamoDB resource
        """
        return boto3.resource(
            'dynamodb',
            region_name=self.dynamodb_region,
            config=self.get_boto_config()
        )

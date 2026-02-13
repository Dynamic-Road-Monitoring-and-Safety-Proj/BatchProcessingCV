"""
Retry decorators with exponential backoff for handling transient failures.
"""

import time
import functools
from typing import Callable, Type, Tuple
from botocore.exceptions import ClientError, BotoCoreError

from .logger import get_logger

logger = get_logger(__name__)


def retry_with_backoff(
    max_retries: int = 3,
    initial_delay: float = 1.0,
    backoff_factor: float = 2.0,
    exceptions: Tuple[Type[Exception], ...] = (ClientError, BotoCoreError, ConnectionError)
):
    """
    Decorator to retry a function with exponential backoff.
    
    Args:
        max_retries: Maximum number of retry attempts
        initial_delay: Initial delay in seconds
        backoff_factor: Multiplier for delay after each retry
        exceptions: Tuple of exceptions to catch and retry
        
    Returns:
        Decorated function
    """
    def decorator(func: Callable):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            delay = initial_delay
            last_exception = None
            
            for attempt in range(max_retries + 1):
                try:
                    return func(*args, **kwargs)
                except exceptions as e:
                    last_exception = e
                    # Don't retry on permanent errors (404 Not Found, 403 Forbidden)
                    if isinstance(e, ClientError):
                        error_code = e.response.get('Error', {}).get('Code', '')
                        if error_code in ('404', 'NoSuchKey', '403'):
                            logger.error(
                                f"{func.__name__} failed with non-retryable error {error_code}: {e}"
                            )
                            raise
                    if attempt < max_retries:
                        logger.warning(
                            f"Attempt {attempt + 1}/{max_retries} failed for {func.__name__}: {e}. "
                            f"Retrying in {delay}s..."
                        )
                        time.sleep(delay)
                        delay *= backoff_factor
                    else:
                        logger.error(
                            f"All {max_retries} retry attempts failed for {func.__name__}: {e}"
                        )
                except Exception as e:
                    # Don't retry on unexpected exceptions
                    logger.error(f"Unexpected error in {func.__name__}: {e}")
                    raise
            
            # If we exhausted all retries, raise the last exception
            raise last_exception
        
        return wrapper
    return decorator


def retry_s3_operation(func: Callable):
    """
    Specialized retry decorator for S3 operations.
    
    Args:
        func: Function to decorate
        
    Returns:
        Decorated function
    """
    return retry_with_backoff(
        max_retries=3,
        initial_delay=1.0,
        backoff_factor=2.0,
        exceptions=(ClientError, BotoCoreError)
    )(func)


def retry_dynamodb_operation(func: Callable):
    """
    Specialized retry decorator for DynamoDB operations.
    
    Args:
        func: Function to decorate
        
    Returns:
        Decorated function
    """
    return retry_with_backoff(
        max_retries=5,
        initial_delay=0.5,
        backoff_factor=2.0,
        exceptions=(ClientError, BotoCoreError)
    )(func)

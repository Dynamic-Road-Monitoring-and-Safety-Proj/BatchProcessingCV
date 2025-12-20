"""Utility modules for the batch processing pipeline."""

__all__ = [
    'setup_logger',
    'get_logger',
    'retry_with_backoff',
    'retry_s3_operation',
    'retry_dynamodb_operation'
]

def __getattr__(name):
    if name in ('setup_logger', 'get_logger'):
        from .logger import setup_logger, get_logger
        return setup_logger if name == 'setup_logger' else get_logger
    elif name in ('retry_with_backoff', 'retry_s3_operation', 'retry_dynamodb_operation'):
        from .retry import retry_with_backoff, retry_s3_operation, retry_dynamodb_operation
        if name == 'retry_with_backoff':
            return retry_with_backoff
        elif name == 'retry_s3_operation':
            return retry_s3_operation
        else:
            return retry_dynamodb_operation
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

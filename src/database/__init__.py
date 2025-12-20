"""Database modules for DynamoDB operations."""

__all__ = ['DynamoDBManager', 'MetricsAggregator', 'TableSchema']

def __getattr__(name):
    if name == 'DynamoDBManager':
        from .dynamodb_manager import DynamoDBManager
        return DynamoDBManager
    elif name == 'MetricsAggregator':
        from .aggregator import MetricsAggregator
        return MetricsAggregator
    elif name == 'TableSchema':
        from .schema import TableSchema
        return TableSchema
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

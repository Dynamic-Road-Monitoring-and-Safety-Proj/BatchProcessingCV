"""Configuration modules for AWS and processing settings."""

__all__ = ['AWSConfig', 'ProcessingConfig', 'PreferencesManager']

def __getattr__(name):
    if name == 'AWSConfig':
        from .aws_config import AWSConfig
        return AWSConfig
    elif name == 'ProcessingConfig':
        from .processing_config import ProcessingConfig
        return ProcessingConfig
    elif name == 'PreferencesManager':
        from .preferences import PreferencesManager
        return PreferencesManager
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

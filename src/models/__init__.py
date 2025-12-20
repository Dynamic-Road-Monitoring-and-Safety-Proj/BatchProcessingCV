"""Model modules for detection and time-series analysis."""

__all__ = ['DetectionModel', 'ProphetModel']

def __getattr__(name):
    if name == 'DetectionModel':
        from .detection_model import DetectionModel
        return DetectionModel
    elif name == 'ProphetModel':
        from .prophet_model import ProphetModel
        return ProphetModel
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

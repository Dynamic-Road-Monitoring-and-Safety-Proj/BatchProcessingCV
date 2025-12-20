"""Processing modules for video, metrics, sensors, and location."""

__all__ = [
    'VideoProcessor',
    'MetricsCalculator',
    'SensorAnalyzer',
    'LocationUtils',
    'EventMerger',
    'VideoAnnotator'
]

def __getattr__(name):
    if name == 'VideoProcessor':
        from .video_processor import VideoProcessor
        return VideoProcessor
    elif name == 'MetricsCalculator':
        from .metrics_calculator import MetricsCalculator
        return MetricsCalculator
    elif name == 'SensorAnalyzer':
        from .sensor_analyzer import SensorAnalyzer
        return SensorAnalyzer
    elif name == 'LocationUtils':
        from .location_utils import LocationUtils
        return LocationUtils
    elif name == 'EventMerger':
        from .event_merger import EventMerger
        return EventMerger
    elif name == 'VideoAnnotator':
        from .video_annotator import VideoAnnotator
        return VideoAnnotator
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

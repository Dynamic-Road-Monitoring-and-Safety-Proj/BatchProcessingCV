"""Data-quality issues. Errors stop an item from being written; warnings are written and flagged.

Every issue also lands in the Quarantine table (keyed by S3 key) for the dashboard's data-quality panel.
"""

from dataclasses import dataclass
from typing import Iterable, Optional

ERROR = "error"
WARNING = "warning"

# errors: the object could not be ingested
BAD_JSON = "bad_json"
UNSUPPORTED_SCHEMA = "unsupported_schema"
MISSING_FIELD = "missing_field"
KIND_MISMATCH = "kind_mismatch"
BAD_TIMESTAMP = "bad_timestamp"
MISFILED_PARTITION = "misfiled_partition"
DEVICE_MISMATCH = "device_mismatch"
UNRECOGNIZED_KEY = "unrecognized_key"
CSV_UNSUPPORTED_FORMAT = "csv_unsupported_format"

# warnings: ingested, but something is off
TIMESTAMP_ISO_NO_OFFSET = "timestamp_iso_no_offset"
BAD_GPS = "bad_gps"
UNKNOWN_TRIGGER = "unknown_trigger"
UNKNOWN_CLASS = "unknown_class"
BOX_OUT_OF_RANGE = "box_out_of_range"
DETECTION_COUNT_MISMATCH = "detection_count_mismatch"
MEDIA_MISSING = "media_missing"
MEDIA_UNREADABLE = "media_unreadable"
MEDIA_MISMATCH = "media_mismatch"
ORPHAN_MEDIA = "orphan_media"
CSV_GAP = "csv_gap"
CSV_OVERLAP = "csv_overlap"
CSV_HEADER_CHANGED = "csv_header_changed"
CSV_BAD_ROWS = "csv_bad_rows"


@dataclass(frozen=True)
class Issue:
    code: str
    detail: str
    severity: str = WARNING


def worst(issues: Iterable[Issue]) -> Optional[str]:
    severities = {i.severity for i in issues}
    if ERROR in severities:
        return ERROR
    return WARNING if severities else None

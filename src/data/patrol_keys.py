"""
Key layout for the capture-day uploads (AI Patrol + continuous sensor CSV).

    patrol/dt=D/device=ID/clips/<D>_<HH-mm-ss-SSS>.mp4 | .json
    patrol/dt=D/device=ID/detections/<HH-mm-ss-SSS>.jpg | .json
    csv/dt=D/device=ID/<D>.part-<12-digit start byte>.csv

D is the capture day in IST, ID a 32-hex install id. Anything else under these
prefixes (legacy dd-mm-yyyy folders, cv/, manual/, videos/) is ignored here.
"""

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any

_PATROL_RE = re.compile(
    r'^patrol/dt=(?P<dt>\d{4}-\d{2}-\d{2})/device=(?P<device>[0-9a-f]{32})/'
    r'(?P<folder>clips|detections)/(?P<stem>[^/]+)\.(?P<ext>json|mp4|jpg)$'
)
_CSV_RE = re.compile(
    r'^csv/dt=(?P<dt>\d{4}-\d{2}-\d{2})/device=(?P<device>[0-9a-f]{32})/'
    r'(?P<dt2>\d{4}-\d{2}-\d{2})\.part-(?P<offset>\d{12})\.csv$'
)

_MEDIA_EXT = {'clips': 'mp4', 'detections': 'jpg'}


@dataclass
class PatrolEventKeys:
    """One Patrol event: its JSON sidecar and its media file (either may be missing)."""
    dt: str
    device_id: str
    folder: str                      # 'clips' | 'detections'
    stem: str                        # file name without extension
    json_obj: Optional[Dict[str, Any]] = None
    media_obj: Optional[Dict[str, Any]] = None

    @property
    def kind(self) -> str:
        return 'clip' if self.folder == 'clips' else 'detection'

    @property
    def checkpoint_key(self) -> str:
        """Sort key used in road_processed_videos (partition key is the device id)."""
        return f"patrol#{self.dt}#{self.kind}#{self.stem}"


@dataclass
class CsvDayKeys:
    """All uploaded parts of one (device, capture day) sensor log."""
    dt: str
    device_id: str
    parts: List[Tuple[int, Dict[str, Any]]] = field(default_factory=list)  # (start byte, s3 object)

    @property
    def checkpoint_key(self) -> str:
        return f"csv#{self.dt}"

    def signature(self) -> str:
        """Changes whenever a part is added or replaced; used to decide re-processing."""
        return '|'.join(
            f"{off}:{obj['size']}:{obj['last_modified'].isoformat()}"
            for off, obj in sorted(self.parts, key=lambda p: p[0])
        )


def strip_root(key: str, root: str) -> Optional[str]:
    """Remove an optional key root (e.g. '_pipeline_test/run-1/'); None if the key is outside it."""
    if not root:
        return None if key.startswith('_pipeline_test/') else key
    return key[len(root):] if key.startswith(root) else None


def group_objects(
    objects: List[Dict[str, Any]],
    root: str = ''
) -> Tuple[Dict[Tuple[str, str, str, str], PatrolEventKeys], Dict[Tuple[str, str], CsvDayKeys], List[str]]:
    """
    Group listed S3 objects into Patrol events and CSV days.

    Args:
        objects: S3Manager.list_objects() output (key, size, last_modified, name)
        root: Optional key root; production uses ''

    Returns:
        (events keyed by (dt, device, folder, stem), csv days keyed by (dt, device), unrecognized keys)
    """
    events: Dict[Tuple[str, str, str, str], PatrolEventKeys] = {}
    days: Dict[Tuple[str, str], CsvDayKeys] = {}
    unrecognized: List[str] = []

    for obj in objects:
        rel = strip_root(obj['key'], root)
        if rel is None:
            continue

        m = _PATROL_RE.match(rel)
        if m:
            folder, ext = m.group('folder'), m.group('ext')
            if ext != 'json' and ext != _MEDIA_EXT[folder]:
                unrecognized.append(obj['key'])
                continue
            k = (m.group('dt'), m.group('device'), folder, m.group('stem'))
            ev = events.setdefault(k, PatrolEventKeys(dt=k[0], device_id=k[1], folder=folder, stem=k[3]))
            if ext == 'json':
                ev.json_obj = obj
            else:
                ev.media_obj = obj
            continue

        m = _CSV_RE.match(rel)
        if m and m.group('dt') == m.group('dt2'):
            k = (m.group('dt'), m.group('device'))
            day = days.setdefault(k, CsvDayKeys(dt=k[0], device_id=k[1]))
            day.parts.append((int(m.group('offset')), obj))
            continue

        if rel.startswith('patrol/dt=') or rel.startswith('csv/dt='):
            unrecognized.append(obj['key'])

    return events, days, unrecognized

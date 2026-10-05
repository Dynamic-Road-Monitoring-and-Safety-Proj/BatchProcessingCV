"""S3 key layout written by the Android app (see PIPELINE_HANDOFF.md section 3).

Only these shapes are in scope; everything else (legacy dd-MM-yyyy folders, videos/, cv/,
manual/, malformed device ids) is ignored. Keys may sit under a test root such as
``_pipeline_test/e2e-123/``; production runs use an empty root, so test data is never listed.
"""

import re
from dataclasses import dataclass
from typing import Optional

from .timeutil import is_valid_day

PATROL_PREFIX = "patrol/dt="
CSV_PREFIX = "csv/dt="

_DT = r"(?P<dt>\d{4}-\d{2}-\d{2})"
_DEV = r"(?P<device>[0-9a-f]{32})"
# Clip stems carry their own date; it is not forced to equal dt= so mis-filed events still
# parse and get reported by validation instead of silently vanishing.
_CLIP_RE = re.compile(
    rf"^patrol/dt={_DT}/device={_DEV}/clips/(?P<stem>\d{{4}}-\d{{2}}-\d{{2}}_\d{{2}}-\d{{2}}-\d{{2}}-\d{{3}})\.(?P<ext>mp4|json)$"
)
_DET_RE = re.compile(
    rf"^patrol/dt={_DT}/device={_DEV}/detections/(?P<stem>\d{{2}}-\d{{2}}-\d{{2}}-\d{{3}})\.(?P<ext>jpg|json)$"
)
_CSV_RE = re.compile(rf"^csv/dt={_DT}/device={_DEV}/(?P<fileday>\d{{4}}-\d{{2}}-\d{{2}})\.part-(?P<offset>\d{{12}})\.csv$")

CLIP = "clip"
DETECTION = "detection"
CSV = "csv"

_SUBDIR = {CLIP: "clips", DETECTION: "detections"}
_MEDIA_EXT = {CLIP: "mp4", DETECTION: "jpg"}


@dataclass(frozen=True)
class ParsedKey:
    key: str  # full S3 key, including any root
    kind: str  # clip | detection | csv
    dt: str
    device: str
    stem: str = ""
    ext: str = ""
    offset: int = -1  # csv part start byte

    @property
    def is_sidecar(self) -> bool:
        return self.ext == "json"


def parse_key(key: str, root: str = "") -> Optional[ParsedKey]:
    """Parse an in-scope key, or return None if it does not match the layout."""
    if not key.startswith(root):
        return None
    rel = key[len(root):]
    for kind, regex in ((CLIP, _CLIP_RE), (DETECTION, _DET_RE)):
        m = regex.match(rel)
        if m:
            if not is_valid_day(m["dt"]):
                return None
            return ParsedKey(key, kind, m["dt"], m["device"], m["stem"], m["ext"])
    m = _CSV_RE.match(rel)
    if m and m["fileday"] == m["dt"] and is_valid_day(m["dt"]):
        return ParsedKey(key, CSV, m["dt"], m["device"], ext="csv", offset=int(m["offset"]))
    return None


def event_prefix(root: str, kind: str, dt: str, device: str) -> str:
    return f"{root}patrol/dt={dt}/device={device}/{_SUBDIR[kind]}/"


def sidecar_key(root: str, kind: str, dt: str, device: str, stem: str) -> str:
    return f"{event_prefix(root, kind, dt, device)}{stem}.json"


def media_key(root: str, kind: str, dt: str, device: str, stem: str) -> str:
    return f"{event_prefix(root, kind, dt, device)}{stem}.{_MEDIA_EXT[kind]}"


def csv_day_prefix(root: str, dt: str, device: str) -> str:
    return f"{root}csv/dt={dt}/device={device}/"

"""Time helpers. Partitions (dt=) are capture days in IST; timestamps are UTC epoch ms."""

import datetime as dt
import re
import time
from typing import Optional

IST = dt.timezone(dt.timedelta(hours=5, minutes=30), "IST")
DAY_MS = 86_400_000

_CLOCK_RE = re.compile(r"^(\d{1,2}):(\d{2}):(\d{2})(?:[.:](\d{1,3}))?$")


def now_ms() -> int:
    return int(time.time() * 1000)


def _ist(ms: int) -> dt.datetime:
    return dt.datetime.fromtimestamp(ms // 1000, IST)


def ist_date(ms: int) -> str:
    """IST calendar day (yyyy-MM-dd) of a UTC epoch-ms instant."""
    return _ist(ms).strftime("%Y-%m-%d")


def ist_hour(ms: int) -> int:
    return _ist(ms).hour


def ist_clock(ms: int) -> str:
    """IST wall clock 'HH:MM:SS.mmm'."""
    return _ist(ms).strftime("%H:%M:%S.") + f"{ms % 1000:03d}"


def utc_iso(ms: int) -> str:
    return dt.datetime.fromtimestamp(ms // 1000, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.") + f"{ms % 1000:03d}Z"


def day_start_ms(day: str) -> int:
    """UTC epoch ms of 00:00:00.000 IST on `day`."""
    d = dt.datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=IST)
    return int(d.timestamp()) * 1000


def is_valid_day(day: str) -> bool:
    try:
        dt.date.fromisoformat(day)
        return True
    except ValueError:
        return False


def clock_to_ms(day_start: int, clock: str) -> Optional[int]:
    """IST wall clock 'HH:mm:ss.SSS' on the day starting at `day_start` (epoch ms) -> epoch ms.

    Used for CSV rows written before the app added TimestampMs. Returns None if unparseable.
    """
    m = _CLOCK_RE.match(clock.strip())
    if not m:
        return None
    h, mi, s = int(m.group(1)), int(m.group(2)), int(m.group(3))
    if h > 23 or mi > 59 or s > 59:
        return None
    frac = m.group(4) or "0"
    millis = int(frac.ljust(3, "0"))
    return day_start + ((h * 60 + mi) * 60 + s) * 1000 + millis


def datetime_to_ms(value: dt.datetime) -> int:
    return int(value.timestamp() * 1000)

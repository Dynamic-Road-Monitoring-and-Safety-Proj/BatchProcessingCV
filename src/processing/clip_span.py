"""
Which AI Patrol photos show the same moment as a clip.

One CV hit on the phone saves both a clip and a photo, and the phone keeps saving photos
while the pothole stays in view. A photo taken while a clip was recording shows the same
pothole as that clip, so it is linked to the clip and not counted a second time.
"""

from typing import Any, Dict, Iterable, List, Optional, Tuple

# Used only when a sidecar does not say how long the clip ran before / after its triggers
DEFAULT_PRE_ROLL_MS = 4500
DEFAULT_POST_ROLL_MS = 1500
# A photo and the clip it belongs to are stamped from the same frame a few 100 ms apart
SLACK_MS = 500


def _int(value) -> Optional[int]:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def clip_span(timestamp_ms: int, triggers: Iterable[Dict[str, Any]], clip: Optional[Dict[str, Any]]) -> Tuple[int, int]:
    """(start_ms, end_ms) the clip recorded: pre-roll before its first trigger, post-roll after its last."""
    clip = clip or {}
    last = max((_int(t.get('t_ms')) or 0 for t in triggers or [] if isinstance(t, dict)), default=0)
    pre, post, duration = _int(clip.get('pre_roll_ms')), _int(clip.get('post_roll_ms')), _int(clip.get('duration_ms'))
    if post is None:
        post = min(DEFAULT_POST_ROLL_MS, duration) if duration else DEFAULT_POST_ROLL_MS
    end = timestamp_ms + last + post
    if pre is not None:
        start = timestamp_ms - pre
    elif duration:
        start = min(timestamp_ms, end - duration)   # the clip always includes its first trigger
    else:
        start = timestamp_ms - DEFAULT_PRE_ROLL_MS
    return start, end


def covering_clip(photo_ms: int, spans: List[Tuple[int, int, str]]) -> Optional[str]:
    """Id of the clip whose span (start, end, id) contains the photo time, the nearest one if several."""
    hits = [(abs(photo_ms - (s + e) / 2), cid) for s, e, cid in spans if s - SLACK_MS <= photo_ms <= e + SLACK_MS]
    return min(hits)[1] if hits else None

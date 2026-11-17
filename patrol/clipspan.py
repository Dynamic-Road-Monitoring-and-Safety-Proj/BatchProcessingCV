"""
Which AI Patrol photos show the same moment as a clip.

One CV hit on the phone saves both a clip and a photo, and the phone keeps saving photos
while the pothole stays in view. A photo taken while a clip was recording shows the same
pothole as that clip, so it is linked to the clip and not counted a second time.
"""

from typing import Any, Dict, Iterable, List, Optional, Tuple

# Same rule as src/processing/clip_span.py (this package does not import the GPU pipeline)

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


def unique_counts(events: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Day counts where a clip and the photos taken while it recorded are one find, not several."""
    clips = [e for e in events if e.get("kind") == "clip"]
    spans = [(*clip_span(e["timestamp_ms"], e.get("triggers"), e.get("clip")), e["sk"]) for e in clips]
    classes = {e["sk"]: set(e.get("classes") or []) for e in clips}
    alone, in_clips = [], 0
    for e in events:
        if e.get("kind") == "clip":
            continue
        owner = covering_clip(e["timestamp_ms"], spans)
        if owner:
            classes[owner] |= set(e.get("classes") or [])
            in_clips += 1
        else:
            alone.append(set(e.get("classes") or []))
    by_class: Dict[str, int] = {}
    for found in [*classes.values(), *alone]:
        for c in found:
            by_class[c] = by_class.get(c, 0) + 1
    return {"unique_events": len(clips) + len(alone), "detections_in_clips": in_clips, "unique_by_class": by_class}

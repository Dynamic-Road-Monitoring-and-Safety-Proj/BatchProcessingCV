"""
Which AI Patrol detections show the same pothole.

The phone saves a clip when its detector fires and a photo at most every 4 s per class while
something stays in view, so one pothole can arrive as several clips and photos. Two detections
of the same class, from one phone on one day, are the same pothole when:

  1. they are at most 1 s apart: one detection moment saved twice (a clip trigger and its
     photo are stamped a few 100 ms apart), or
  2. they are at most 30 s apart and the two images show the same view: at least 150 matching
     image points and, for two photos, boxes that overlap by at least 30% once one image is
     mapped onto the other. This is the car standing or creeping in traffic.

Matches chain, so a phone waiting at a signal saving the same view every 4 s is one pothole.
Detections further apart in time, or of a road that has moved on, stay separate.

The thresholds were chosen by checking real pairs by eye: within 1 s they were always the same
moment; with a moving car, images 1-2 s apart already show a different stretch of road; a car
waiting at a signal or a fuel pump kept saving the same view for 20-30 s between saves.

Kept identical in src/processing/same_pothole.py (the two pipelines do not import each other);
a test fails if the copies differ.
"""

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

SAME_MOMENT_MS = 1000
MAX_GAP_MS = 30000
MIN_MATCHES = 150
MIN_BOX_OVERLAP = 0.3
_SIZE = (360, 640)   # images are compared at this size (w, h); the phone stores them portrait


@dataclass
class Detection:
    """One clip or photo. `moments` are (time_ms, offset of that moment in the clip or None for a photo)."""
    id: str
    kind: str                                    # 'clip' or 'photo'
    classes: frozenset
    moments: List[Tuple[int, Optional[int]]]
    boxes: Dict[str, Tuple[float, float, float, float]] = field(default_factory=dict)   # class -> x0, y0, x1, y1
    media: Optional[Callable[[], Optional[str]]] = None     # returns a local file path, or None
    clip: Dict[str, Any] = field(default_factory=dict)


def detection(id: str, kind: str, timestamp_ms: int, classes: Iterable[str], boxes: Iterable[Dict[str, Any]] = (),
              triggers: Iterable[Dict[str, Any]] = (), clip: Optional[Dict[str, Any]] = None,
              media: Optional[Callable[[], Optional[str]]] = None) -> Detection:
    """A Detection from normalized sidecar fields (boxes: normalized x, y, w, h with a class)."""
    clip = clip or {}
    if kind == 'clip':
        pre = _int(clip.get('pre_roll_ms'))
        moments = [(timestamp_ms + (_int(t.get('t_ms')) or 0),
                    None if pre is None else pre + (_int(t.get('t_ms')) or 0))
                   for t in triggers or [] if isinstance(t, dict) and t.get('class')]
        moments = moments or [(timestamp_ms, pre)]
    else:
        moments = [(timestamp_ms, None)]
    first_box: Dict[str, Tuple[float, float, float, float]] = {}
    for b in boxes or []:
        c = b.get('class')
        vals = [_float(b.get(k)) for k in ('x', 'y', 'w', 'h')]
        if c and c not in first_box and None not in vals:
            x, y, w, h = vals
            first_box[c] = (x, y, x + w, y + h)
    return Detection(id=id, kind='clip' if kind == 'clip' else 'photo', classes=frozenset(c for c in classes if c),
                     moments=moments, boxes=first_box, media=media, clip=clip)


def groups(dets: List[Detection]) -> Dict[str, str]:
    """{detection id: id of the first detection (by time) of its same-pothole group}."""
    parent = {d.id: d.id for d in dets}

    def root(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    views = _Views()
    ordered = sorted(dets, key=lambda d: (min(t for t, _ in d.moments), d.id))
    for i, a in enumerate(ordered):
        a_end = max(t for t, _ in a.moments)
        for b in ordered[i + 1:]:
            if min(t for t, _ in b.moments) - a_end > MAX_GAP_MS:
                break
            if root(a.id) != root(b.id) and same_pothole(a, b, views):
                parent[root(b.id)] = root(a.id)
    first = {}
    for d in ordered:
        first.setdefault(root(d.id), d.id)
    return {d.id: first[root(d.id)] for d in dets}


def same_pothole(a: Detection, b: Detection, views: Optional['_Views'] = None) -> bool:
    shared = a.classes & b.classes
    if not shared:
        return False
    gap, (ta, oa), (tb, ob) = min((abs(x[0] - y[0]), x, y) for x in a.moments for y in b.moments)
    if gap <= SAME_MOMENT_MS:
        return True
    if gap > MAX_GAP_MS:
        return False
    if ta > tb:                          # look from the earlier detection to the later one
        a, b, oa, ob = b, a, ob, oa
    cls = sorted(shared)[0]
    matches, overlap = (views or _Views()).compare(a, oa, b, ob, a.boxes.get(cls), b.boxes.get(cls))
    return matches >= MIN_MATCHES and (overlap is None or overlap >= MIN_BOX_OVERLAP)


def unique_counts(dets: List[Detection], group_of: Dict[str, str]) -> Dict[str, Any]:
    """Each same-pothole group counts once per class."""
    classes: Dict[str, set] = {}
    for d in dets:
        classes.setdefault(group_of.get(d.id, d.id), set()).update(d.classes)
    by_class: Dict[str, int] = {}
    for found in classes.values():
        for c in found:
            by_class[c] = by_class.get(c, 0) + 1
    return {'unique_events': len(classes), 'repeat_detections': len(dets) - len(classes), 'unique_by_class': by_class}


class _Views:
    """Image features per (detection, moment), computed once; compare() maps one view onto another."""

    def __init__(self):
        self._cache: Dict[Tuple[str, Optional[int]], Any] = {}

    def _features(self, d: Detection, offset: Optional[int]):
        key = (d.id, offset)
        if key not in self._cache:
            self._cache[key] = None
            try:
                import cv2
                img = _image(d, offset)
                if img is not None:
                    kp, desc = cv2.ORB_create(1500).detectAndCompute(img, None)
                    self._cache[key] = (kp, desc)
            except Exception:
                self._cache[key] = None
        return self._cache[key]

    def compare(self, a, oa, b, ob, box_a, box_b) -> Tuple[int, Optional[float]]:
        """(matching points, overlap of a's box mapped into b with b's box, if both have one)"""
        fa, fb = self._features(a, oa), self._features(b, ob)
        if not fa or not fb or fa[1] is None or fb[1] is None or len(fa[0]) < 8 or len(fb[0]) < 8:
            return 0, None
        import cv2
        import numpy as np
        matches = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(fa[1], fb[1])
        if len(matches) < 8:
            return 0, None
        pa = np.float32([fa[0][m.queryIdx].pt for m in matches])
        pb = np.float32([fb[0][m.trainIdx].pt for m in matches])
        H, mask = cv2.findHomography(pa, pb, cv2.RANSAC, 5.0)
        if H is None:
            return 0, None
        inliers = int(mask.sum())
        if box_a is None or box_b is None:
            return inliers, None
        W, Hh = _SIZE
        pts = cv2.perspectiveTransform(
            np.float32([[[box_a[0] * W, box_a[1] * Hh]], [[box_a[2] * W, box_a[1] * Hh]],
                        [[box_a[0] * W, box_a[3] * Hh]], [[box_a[2] * W, box_a[3] * Hh]]]), H).reshape(-1, 2)
        x0, y0 = pts.min(0) / [W, Hh]
        x1, y1 = pts.max(0) / [W, Hh]
        bx0, by0, bx1, by1 = box_b
        inter = max(0.0, min(x1, bx1) - max(x0, bx0)) * max(0.0, min(y1, by1) - max(y0, by0))
        union = (x1 - x0) * (y1 - y0) + (bx1 - bx0) * (by1 - by0) - inter
        return inliers, float(inter / union) if union > 0 else 0.0


def _image(d: Detection, offset: Optional[int]):
    import cv2
    path = d.media() if d.media else None
    if not path:
        return None
    if d.kind == 'photo':
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    else:
        cap = cv2.VideoCapture(path)
        try:
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or _int(d.clip.get('frame_count')) or 1
            duration = _int(d.clip.get('duration_ms')) or 0
            idx = min(n - 1, max(0, round((offset or 0) / duration * n))) if duration else n // 2
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
        finally:
            cap.release()
        img = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if ok else None
    # Boxes are normalized on the image as stored, so images are compared as stored too
    return None if img is None else cv2.resize(img, _SIZE)


def _int(value) -> Optional[int]:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _float(value) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None

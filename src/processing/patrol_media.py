"""
Media helpers for AI Patrol clips and detection photos.

Orientation (checked against real uploads):
- Clips are 1280x720 sensor frames with a container rotation tag that does not
  match how the phone was held. The sidecar's clip.rotation_hint_deg does:
  rotating the raw sensor frame clockwise by (rotation_hint_deg - 90) gives an
  upright picture (hint 90 -> already upright, hint 270 -> upside down).
- Detection photos are stored portrait (720x1280). When the phone was held in
  landscape (clip hints 90/270 in the same session) they must be rotated 90
  degrees counter-clockwise to be upright.
Frames are therefore decoded WITHOUT the container rotation and rotated here.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path as _Path
from typing import Dict, Any, List, Optional, Tuple

import cv2
import numpy as np

_project_root = str(_Path(__file__).parent.parent.parent.resolve())
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from src.utils.logger import get_logger

logger = get_logger(__name__)

_ROTATE = {
    90: cv2.ROTATE_90_CLOCKWISE,
    180: cv2.ROTATE_180,
    270: cv2.ROTATE_90_COUNTERCLOCKWISE,
}

PHONE_COLOR = (255, 160, 0)    # BGR: blue-ish, boxes the phone drew
SERVER_COLOR = (0, 0, 255)     # BGR: red, boxes the server model found


def clip_upright_rotation(rotation_hint_deg: Optional[int]) -> int:
    """Clockwise rotation (0/90/180/270) that makes a raw clip frame upright."""
    if rotation_hint_deg is None:
        return 0
    return int(rotation_hint_deg - 90) % 360


def photo_upright_rotation(session_hint_deg: Optional[int]) -> int:
    """Clockwise rotation that makes a stored detection photo upright."""
    if session_hint_deg in (0, 180):
        return 0
    # Landscape holds (hint 90/270) and unknown sessions: every upload so far was landscape.
    return 270


def rotate(frame: np.ndarray, deg_cw: int) -> np.ndarray:
    deg_cw %= 360
    return frame if deg_cw == 0 else cv2.rotate(frame, _ROTATE[deg_cw])


def rotate_norm_box(box: Dict[str, float], deg_cw: int) -> Dict[str, float]:
    """Rotate a normalized top-left xywh box together with its image."""
    x, y, w, h = box['x'], box['y'], box['w'], box['h']
    deg_cw %= 360
    if deg_cw == 90:
        x, y, w, h = 1.0 - (y + h), x, h, w
    elif deg_cw == 180:
        x, y = 1.0 - (x + w), 1.0 - (y + h)
    elif deg_cw == 270:
        x, y, w, h = y, 1.0 - (x + w), h, w
    return {**box, 'x': x, 'y': y, 'w': w, 'h': h}


def xyxy_to_norm(bbox, width: int, height: int) -> Dict[str, float]:
    x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
    return {'x': x1 / width, 'y': y1 / height, 'w': (x2 - x1) / width, 'h': (y2 - y1) / height}


def iou(a: Dict[str, float], b: Dict[str, float]) -> float:
    ax2, ay2 = a['x'] + a['w'], a['y'] + a['h']
    bx2, by2 = b['x'] + b['w'], b['y'] + b['h']
    iw = max(0.0, min(ax2, bx2) - max(a['x'], b['x']))
    ih = max(0.0, min(ay2, by2) - max(a['y'], b['y']))
    inter = iw * ih
    union = a['w'] * a['h'] + b['w'] * b['h'] - inter
    return inter / union if union > 0 else 0.0


def read_clip_frames(path: str, width: int = 1280, height: int = 720) -> List[np.ndarray]:
    """
    Decode every frame of a clip as raw sensor frames (container rotation ignored).

    Uses ffmpeg when available (exact), otherwise OpenCV with auto-orientation off.
    """
    ffmpeg = shutil.which('ffmpeg')
    if ffmpeg:
        if shutil.which('ffprobe'):
            probe = subprocess.run(
                ['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream=width,height',
                 '-of', 'csv=p=0', path], capture_output=True, text=True, timeout=60)
            try:
                width, height = [int(v) for v in probe.stdout.strip().split(',')[:2]]
            except ValueError:
                pass
        else:
            # No ffprobe (e.g. the imageio-ffmpeg binary): use the coded size OpenCV reports
            cap = cv2.VideoCapture(path)
            if hasattr(cv2, 'CAP_PROP_ORIENTATION_AUTO'):
                cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
            ok, first = cap.read()
            cap.release()
            if ok:
                height, width = first.shape[:2]
        # Pass frames through as recorded: the clips are variable frame rate (~5 fps in a
        # 15 fps container) and the default constant-rate output would duplicate frames.
        for passthrough in (['-fps_mode', 'passthrough'], ['-vsync', '0']):
            proc = subprocess.run(
                [ffmpeg, '-v', 'error', '-noautorotate', '-i', path, *passthrough,
                 '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-'],
                capture_output=True, timeout=300)
            if proc.returncode == 0:
                break
        if proc.returncode == 0 and proc.stdout:
            n = len(proc.stdout) // (width * height * 3)
            buf = np.frombuffer(proc.stdout[:n * width * height * 3], dtype=np.uint8)
            return [f.copy() for f in buf.reshape(n, height, width, 3)]
        logger.warning(f"ffmpeg decode failed for {os.path.basename(path)}; falling back to OpenCV")

    cap = cv2.VideoCapture(path)
    if hasattr(cv2, 'CAP_PROP_ORIENTATION_AUTO'):
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    return frames


def write_h264(frames: List[np.ndarray], out_path: str, fps: float) -> bool:
    """Write frames as browser-playable H.264 MP4 (ffmpeg libx264, else OpenCV avc1)."""
    if not frames:
        return False
    h, w = frames[0].shape[:2]
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fps = max(1.0, min(float(fps or 5.0), 30.0))
    ffmpeg = shutil.which('ffmpeg')
    if ffmpeg:
        proc = subprocess.run(
            [ffmpeg, '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{w}x{h}',
             '-r', f'{fps:.3f}', '-i', '-', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '26',
             '-pix_fmt', 'yuv420p', '-movflags', '+faststart', out_path],
            input=b''.join(f.tobytes() for f in frames), capture_output=True, timeout=300)
        if proc.returncode == 0 and os.path.getsize(out_path) > 0:
            return True
        logger.warning(f"ffmpeg encode failed: {proc.stderr[-300:]!r}")
    for codec in ('avc1', 'H264'):
        out = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*codec), fps, (w, h))
        if out.isOpened():
            for f in frames:
                out.write(f)
            out.release()
            if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
                return True
    logger.warning("No H.264 encoder available; annotated clip not written")
    return False


def draw_norm_boxes(frame: np.ndarray, boxes: List[Dict[str, Any]], color, prefix: str) -> np.ndarray:
    """Draw normalized xywh boxes with '<prefix> <class> <conf>' labels."""
    h, w = frame.shape[:2]
    thickness = max(2, int(round(min(h, w) / 300)))
    scale = max(0.5, min(h, w) / 900)
    for b in boxes:
        x1, y1 = int(b['x'] * w), int(b['y'] * h)
        x2, y2 = int((b['x'] + b['w']) * w), int((b['y'] + b['h']) * h)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
        label = f"{prefix} {b.get('class', '')} {b.get('confidence', 0):.2f}".strip()
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        ty = max(th + 4, y1)
        cv2.rectangle(frame, (x1, ty - th - 4), (x1 + tw + 4, ty), color, -1)
        cv2.putText(frame, label, (x1 + 2, ty - 3), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)
    return frame

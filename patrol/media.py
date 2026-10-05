"""Media checks: ffprobe for event clips, a JPEG header read for detection stills.

S3 already guarantees the bytes arrived intact (Content-MD5); these checks prove they decode
and agree with the sidecar.
"""

import json
import subprocess
from typing import Optional

from . import issues as I
from .issues import Issue

FRAME_TOLERANCE = 2
DURATION_TOLERANCE_MS = 500  # real clips run ~0.2-0.3 s longer than the sidecar's duration_ms

# JPEG start-of-frame markers (baseline, progressive, lossless, arithmetic variants)
_SOF_MARKERS = {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}


class MediaError(Exception):
    """The file is not a readable clip/image."""


class ToolMissing(RuntimeError):
    """ffprobe is not installed: a deployment problem, not a media problem."""


def _int(value) -> Optional[int]:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def parse_probe(data: dict) -> dict:
    streams = data.get("streams") or []
    if not streams:
        raise MediaError("no video stream")
    s = streams[0]
    rotation = 0
    for side in s.get("side_data_list") or []:
        if "rotation" in side:
            rotation = int(float(side["rotation"]))
    try:
        duration_ms = round(float(data["format"]["duration"]) * 1000)
    except (KeyError, TypeError, ValueError):
        duration_ms = None
    return {
        "codec": s.get("codec_name"),
        "width": _int(s.get("width")),
        "height": _int(s.get("height")),
        "frames": _int(s.get("nb_read_frames")),
        "duration_ms": duration_ms,
        "rotation": rotation,
    }


def probe_clip(path: str, ffprobe: str = "ffprobe", timeout: int = 60) -> dict:
    cmd = [
        ffprobe, "-v", "error", "-select_streams", "v:0", "-count_frames",
        "-show_entries", "stream=codec_name,width,height,nb_read_frames:stream_side_data=rotation:format=duration",
        "-of", "json", path,
    ]
    try:
        out = subprocess.run(cmd, capture_output=True, timeout=timeout, check=False)
    except FileNotFoundError as e:
        raise ToolMissing(f"{ffprobe} not found") from e
    except subprocess.TimeoutExpired:
        raise MediaError(f"ffprobe timed out after {timeout}s")
    if out.returncode != 0:
        # drop the (temporary) file path so the message is stable across runs
        msg = out.stderr.decode("utf-8", "replace").replace(f"{path}: ", "").strip().splitlines()
        raise MediaError(msg[-1][:300] if msg else f"ffprobe exited {out.returncode}")
    try:
        return parse_probe(json.loads(out.stdout or b"{}"))
    except ValueError as e:
        raise MediaError(f"unreadable ffprobe output: {e}")


def check_clip(probe: dict, clip: dict) -> list:
    """Compare ffprobe's view of the MP4 with the sidecar's clip block."""
    problems = []
    if probe.get("codec") != "h264":
        problems.append(f"codec {probe.get('codec')!r}, expected h264")
    for k in ("width", "height"):
        if clip.get(k) and probe.get(k) and clip[k] != probe[k]:
            problems.append(f"{k} {probe[k]} vs sidecar {clip[k]}")
    if clip.get("frame_count") is not None and probe.get("frames") is not None:
        if abs(probe["frames"] - clip["frame_count"]) > FRAME_TOLERANCE:
            problems.append(f"{probe['frames']} frames vs sidecar {clip['frame_count']}")
    if clip.get("duration_ms") is not None and probe.get("duration_ms") is not None:
        if abs(probe["duration_ms"] - clip["duration_ms"]) > DURATION_TOLERANCE_MS:
            problems.append(f"{probe['duration_ms']} ms vs sidecar {clip['duration_ms']} ms")
    return [Issue(I.MEDIA_MISMATCH, "; ".join(problems))] if problems else []


def jpeg_size(data: bytes) -> tuple:
    """(width, height) from the JPEG frame header, without decoding pixels."""
    if data[:2] != b"\xff\xd8":
        raise MediaError("not a JPEG (no start-of-image marker)")
    i, n = 2, len(data)
    while i < n:
        if data[i] != 0xFF:
            raise MediaError("corrupt JPEG marker stream")
        while i < n and data[i] == 0xFF:  # fill bytes
            i += 1
        if i >= n:
            break
        marker = data[i]
        i += 1
        if marker in (0xD9, 0xDA):  # end of image / start of scan before any frame header
            break
        if marker == 0x01 or 0xD0 <= marker <= 0xD7:  # markers without a length
            continue
        if i + 2 > n:
            break
        length = int.from_bytes(data[i:i + 2], "big")
        if length < 2:
            raise MediaError("corrupt JPEG segment length")
        if marker in _SOF_MARKERS:
            if i + 7 > n:
                break
            return int.from_bytes(data[i + 5:i + 7], "big"), int.from_bytes(data[i + 3:i + 5], "big")
        i += length
    raise MediaError("no JPEG frame header found")


def check_image(size: tuple, image: dict) -> list:
    w, h = size
    if image.get("width") and image.get("height") and (w, h) != (image["width"], image["height"]):
        return [Issue(I.MEDIA_MISMATCH, f"image is {w}x{h}, sidecar says {image['width']}x{image['height']}")]
    return []

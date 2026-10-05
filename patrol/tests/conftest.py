import shutil
import subprocess

import pytest


def _ffmpeg(tmp_path_factory, name, args):
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg not installed")
    path = tmp_path_factory.mktemp("media") / name
    subprocess.run(["ffmpeg", "-v", "error", "-y", *args, str(path)], check=True)
    return path.read_bytes()


@pytest.fixture(scope="session")
def real_mp4(tmp_path_factory):
    """A decodable clip shaped like the app's: 1280x720 H.264, 5 fps, 6 s (30 frames)."""
    return _ffmpeg(tmp_path_factory, "clip.mp4", [
        "-f", "lavfi", "-i", "testsrc=size=1280x720:rate=5", "-t", "6",
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
    ])


@pytest.fixture(scope="session")
def real_jpg(tmp_path_factory):
    return _ffmpeg(tmp_path_factory, "frame.jpg", ["-f", "lavfi", "-i", "color=c=gray:s=1280x720", "-frames:v", "1"])

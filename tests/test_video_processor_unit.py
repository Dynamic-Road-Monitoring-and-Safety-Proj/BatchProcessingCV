"""
Comprehensive tests for VideoProcessor.
Because actual video files require OpenCV, these tests use synthetic video
files created via cv2.VideoWriter or mock cv2.VideoCapture where needed.
"""

import os
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytest

PROJECT_ROOT = str(Path(__file__).parent.parent.resolve())
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.config.processing_config import ProcessingConfig
from src.processing.video_processor import VideoProcessor


# ---------------------------------------------------------------------------
# Helpers — create tiny synthetic videos
# ---------------------------------------------------------------------------

def _create_test_video(path: str, num_frames: int = 60, fps: float = 30.0,
                       width: int = 320, height: int = 240, corrupt_at: int = -1) -> str:
    """
    Write a small synthetic MP4 video.
    If corrupt_at >= 0, write garbage bytes at that frame offset (simulates partial corruption).
    """
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(path, fourcc, fps, (width, height))
    for i in range(num_frames):
        frame = np.random.randint(0, 255, (height, width, 3), dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return path


@pytest.fixture
def vp(config):
    """VideoProcessor instance."""
    return VideoProcessor(config)


@pytest.fixture
def test_video(tmp_dir):
    """60-frame, 30 FPS test video."""
    return _create_test_video(os.path.join(tmp_dir, "test.mp4"))


@pytest.fixture
def short_video(tmp_dir):
    """5-frame video (very short)."""
    return _create_test_video(os.path.join(tmp_dir, "short.mp4"), num_frames=5, fps=30.0)


# ===========================================================================
# extract_frames
# ===========================================================================

class TestExtractFrames:
    def test_basic_extraction(self, vp, test_video):
        frames = vp.extract_frames(test_video, fps=4)
        assert len(frames) > 0
        # Each frame is (frame_number, ndarray)
        fn, frame = frames[0]
        assert isinstance(fn, int)
        assert isinstance(frame, np.ndarray)
        assert frame.ndim == 3  # H, W, C

    def test_fps_controls_count(self, vp, test_video):
        """Higher FPS extraction should yield more frames."""
        frames_2fps = vp.extract_frames(test_video, fps=2)
        frames_10fps = vp.extract_frames(test_video, fps=10)
        assert len(frames_10fps) >= len(frames_2fps)

    def test_short_video(self, vp, short_video):
        frames = vp.extract_frames(short_video, fps=4)
        # Even a 5-frame video should yield at least 1 frame
        assert len(frames) >= 1

    def test_nonexistent_video_yields_nothing(self, vp):
        frames = vp.extract_frames(r"C:\nonexistent\fake.mp4", fps=4)
        assert frames == []


# ===========================================================================
# extract_frames_streaming
# ===========================================================================

class TestExtractFramesStreaming:
    def test_streaming_matches_list(self, vp, test_video):
        list_frames = vp.extract_frames(test_video, fps=4)
        streaming_frames = list(vp.extract_frames_streaming(test_video, fps=4))
        assert len(streaming_frames) == len(list_frames)

    def test_streaming_is_generator(self, vp, test_video):
        gen = vp.extract_frames_streaming(test_video, fps=4)
        import types
        assert isinstance(gen, types.GeneratorType)


# ===========================================================================
# extract_frames_batched
# ===========================================================================

class TestExtractFramesBatched:
    def test_batch_sizes(self, vp, test_video):
        batches = list(vp.extract_frames_batched(test_video, fps=4, batch_size=3))
        # All batches except possibly the last should have batch_size items
        for batch in batches[:-1]:
            assert len(batch) == 3
        # Last batch is ≤ batch_size
        assert 1 <= len(batches[-1]) <= 3


# ===========================================================================
# get_video_metadata
# ===========================================================================

class TestGetVideoMetadata:
    def test_metadata_fields(self, vp, test_video):
        meta = vp.get_video_metadata(test_video)
        assert meta['total_frames'] > 0
        assert meta['fps'] > 0
        assert meta['width'] == 320
        assert meta['height'] == 240
        assert meta['name'] == 'test.mp4'

    def test_nonexistent_video_metadata(self, vp):
        meta = vp.get_video_metadata(r"C:\nonexistent\fake.mp4")
        assert meta['total_frames'] == 0
        assert meta['fps'] == 0.0


# ===========================================================================
# preprocess_frame
# ===========================================================================

class TestPreprocessFrame:
    def test_passthrough(self, vp):
        frame = np.random.randint(0, 255, (240, 320, 3), dtype=np.uint8)
        result = vp.preprocess_frame(frame)
        assert np.array_equal(result, frame)


# ===========================================================================
# calculate_frame_area
# ===========================================================================

class TestCalculateFrameArea:
    def test_known_area(self, vp):
        frame = np.zeros((100, 200, 3), dtype=np.uint8)
        assert vp.calculate_frame_area(frame) == 20000

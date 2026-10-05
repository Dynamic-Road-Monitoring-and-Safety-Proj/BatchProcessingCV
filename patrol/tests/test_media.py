import pytest

from patrol import issues as I
from patrol.media import MediaError, ToolMissing, check_clip, check_image, jpeg_size, parse_probe, probe_clip
from patrol.tests.factory import FAKE_JPG, FAKE_MP4

SIDECAR_CLIP = {"frame_count": 30, "duration_ms": 6000, "width": 1280, "height": 720}


def test_probe_real_clip(real_mp4, tmp_path):
    path = tmp_path / "c.mp4"
    path.write_bytes(real_mp4)
    p = probe_clip(str(path))
    assert (p["codec"], p["width"], p["height"], p["frames"]) == ("h264", 1280, 720, 30)
    assert abs(p["duration_ms"] - 6000) <= 100
    assert check_clip(p, SIDECAR_CLIP) == []


def test_phone_sim_fake_clip_is_unreadable(tmp_path):
    path = tmp_path / "fake.mp4"
    path.write_bytes(FAKE_MP4)
    with pytest.raises(MediaError) as e:
        probe_clip(str(path))
    assert str(tmp_path) not in str(e.value)  # stable message: no temp paths in the quarantine


def test_missing_ffprobe_is_not_blamed_on_the_media(tmp_path):
    with pytest.raises(ToolMissing):
        probe_clip(str(tmp_path / "x.mp4"), ffprobe="/nonexistent/ffprobe")


def test_parse_probe_of_a_real_patrol_clip():
    # ffprobe output for the real clip 2026-10-01_19-39-35-179.mp4 (sidecar: 29 frames, 6849 ms)
    data = {"streams": [{"codec_name": "h264", "width": 1280, "height": 720, "nb_read_frames": "29",
                         "side_data_list": [{"side_data_type": "Display Matrix", "rotation": -90}]}],
            "format": {"duration": "7.115678"}}
    p = parse_probe(data)
    assert p == {"codec": "h264", "width": 1280, "height": 720, "frames": 29, "duration_ms": 7116, "rotation": -90}
    assert check_clip(p, {"frame_count": 29, "duration_ms": 6849, "width": 1280, "height": 720}) == []


def test_clip_mismatch_is_reported():
    p = {"codec": "mpeg4", "width": 640, "height": 480, "frames": 10, "duration_ms": 2000, "rotation": 0}
    (issue,) = check_clip(p, SIDECAR_CLIP)
    assert issue.code == I.MEDIA_MISMATCH
    for fragment in ("codec 'mpeg4'", "width 640", "10 frames", "2000 ms"):
        assert fragment in issue.detail


def test_parse_probe_without_streams():
    with pytest.raises(MediaError):
        parse_probe({"streams": []})


def test_jpeg_size(real_jpg):
    assert jpeg_size(real_jpg) == (1280, 720)
    assert check_image((1280, 720), {"width": 1280, "height": 720}) == []
    assert check_image((640, 480), {"width": 1280, "height": 720})[0].code == I.MEDIA_MISMATCH


@pytest.mark.parametrize("data", [FAKE_JPG, b"", b"GIF89a", b"\xff\xd8\xff\xc0\x00"])
def test_unreadable_jpegs(data):
    with pytest.raises(MediaError):
        jpeg_size(data)


def test_jpeg_truncated_after_header(real_jpg):
    with pytest.raises(MediaError):
        jpeg_size(real_jpg[:20])

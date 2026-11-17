import cv2
import numpy as np

from patrol.samepothole import detection, groups, same_pothole, unique_counts

T = 1_790_863_775_179
BOX = {"class": "pothole", "x": 0.3, "y": 0.6, "w": 0.3, "h": 0.15}


def scene(seed):
    """A textured road-like view (portrait, as the phone stores it)."""
    rng = np.random.default_rng(seed)
    img = np.full((640, 360, 3), 120, np.uint8)
    for _ in range(400):
        x, y, r = int(rng.integers(0, 360)), int(rng.integers(0, 640)), int(rng.integers(3, 18))
        cv2.circle(img, (x, y), r, tuple(int(c) for c in rng.integers(0, 255, 3)), -1)
    return img


def save(tmp_path, name, img):
    path = str(tmp_path / f"{name}.jpg")
    cv2.imwrite(path, img)
    return lambda: path


def photo(tmp_path, name, t, img, box=BOX, cls="pothole"):
    return detection(name, "photo", t, [cls], [dict(box, **{"class": cls})], media=save(tmp_path, name, img))


def test_same_detection_moment_is_one_pothole_without_looking():
    clip = detection("c", "clip", T, ["pothole"], triggers=[{"t_ms": 0, "class": "pothole"}], clip={"pre_roll_ms": 7000})
    assert same_pothole(clip, detection("p", "photo", T - 300, ["pothole"]))
    assert not same_pothole(clip, detection("p", "photo", T - 3900, ["pothole"]))   # in the pre-roll, not the same moment
    assert not same_pothole(clip, detection("m", "photo", T - 300, ["manhole"]))   # other class


def test_a_later_trigger_of_the_clip_counts_as_its_moment():
    clip = detection("c", "clip", T, ["pothole"], triggers=[{"t_ms": 0, "class": "pothole"}, {"t_ms": 1139, "class": "pothole"}])
    assert same_pothole(clip, detection("p", "photo", T + 1139, ["pothole"]))


def test_car_waiting_the_same_view_saved_again_is_one_pothole(tmp_path):
    view = scene(1)
    nudged = cv2.warpAffine(view, np.float32([[1.02, 0, -4], [0, 1.02, -6]]), (360, 640))
    a, b = photo(tmp_path, "a", T, view), photo(tmp_path, "b", T + 4000, nudged)
    assert same_pothole(a, b)


def test_moving_on_to_another_view_is_another_pothole(tmp_path):
    a, b = photo(tmp_path, "a", T, scene(1)), photo(tmp_path, "b", T + 4000, scene(2))
    assert not same_pothole(a, b)


def test_same_view_but_the_box_on_something_else_is_another_pothole(tmp_path):
    view = scene(1)
    a = photo(tmp_path, "a", T, view, {"x": 0.05, "y": 0.1, "w": 0.2, "h": 0.1})
    b = photo(tmp_path, "b", T + 4000, view, {"x": 0.7, "y": 0.8, "w": 0.2, "h": 0.1})
    assert not same_pothole(a, b)


def test_too_far_apart_in_time_never_matches(tmp_path):
    view = scene(1)
    assert not same_pothole(photo(tmp_path, "a", T, view), photo(tmp_path, "b", T + 31_000, view))


def test_missing_media_only_means_no_visual_match():
    a = detection("a", "photo", T, ["pothole"], [BOX], media=lambda: None)
    b = detection("b", "photo", T + 4000, ["pothole"], [BOX], media=lambda: "/nonexistent.jpg")
    assert not same_pothole(a, b)


def test_waiting_at_a_signal_chains_into_one_pothole_and_counts_once(tmp_path):
    view = scene(3)
    dets = [photo(tmp_path, f"p{i}", T + i * 4000, view) for i in range(5)]       # 16 s at a signal
    dets.append(photo(tmp_path, "far", T + 60_000, scene(4)))
    dets.append(photo(tmp_path, "man", T + 60_500, scene(4), cls="manhole"))
    g = groups(dets)
    assert {g[f"p{i}"] for i in range(5)} == {"p0"}
    assert unique_counts(dets, g) == {"unique_events": 3, "repeat_detections": 4,
                                      "unique_by_class": {"pothole": 2, "manhole": 1}}

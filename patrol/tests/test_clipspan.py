from patrol.clipspan import SLACK_MS, clip_span, covering_clip, unique_counts

T = 1_790_863_775_179


def test_span_uses_the_sidecar_rolls_around_first_and_last_trigger():
    triggers = [{"source": "cv", "t_ms": 0}, {"source": "sensor", "t_ms": 300}]
    assert clip_span(T, triggers, {"pre_roll_ms": 5349, "post_roll_ms": 1500, "duration_ms": 6849}) == (T - 5349, T + 1800)


def test_span_without_rolls_always_includes_the_first_trigger():
    # 1 s clips stored without pre/post roll: the span cannot start after the trigger
    start, end = clip_span(T, [{"source": "cv", "t_ms": 0}], {"duration_ms": 966})
    assert (start, end) == (T, T + 966)


def test_photo_inside_a_clip_belongs_to_it_and_one_outside_does_not():
    spans = [(T - 1000, T + 1000, "a"), (T + 20_000, T + 22_000, "b")]
    assert covering_clip(T - 106, spans) == "a"
    assert covering_clip(T + 1000 + SLACK_MS, spans) == "a"
    assert covering_clip(T + 4000, spans) is None       # the next photo 4 s later is a new find
    assert covering_clip(T + 21_000, spans) == "b"


def _clip(sk, ts, classes, **clip):
    return {"kind": "clip", "sk": sk, "timestamp_ms": ts, "classes": classes,
            "triggers": [{"source": "cv", "t_ms": 0}], "clip": {"pre_roll_ms": 1000, "post_roll_ms": 1000, **clip}}


def _photo(ts, classes):
    return {"kind": "detection", "sk": f"{ts}#det", "timestamp_ms": ts, "classes": classes}


def test_clip_and_its_photos_count_once_per_class():
    events = [
        _clip("c1", T, ["pothole"]),
        _photo(T - 100, ["pothole"]),               # the same CV hit saved as a photo
        _photo(T + 500, ["pothole", "manhole"]),    # still in the same clip: adds the manhole, not a pothole
        _photo(T + 9000, ["pothole"]),              # after the clip ended: its own find
        _clip("c2", T + 30_000, []),                # sensor-only clip
    ]
    assert unique_counts(events) == {
        "unique_events": 3, "detections_in_clips": 2, "unique_by_class": {"pothole": 2, "manhole": 1}}


def test_photos_without_any_clip_still_count():
    assert unique_counts([_photo(T, ["pothole"]), _photo(T + 4000, ["pothole"])])["unique_by_class"] == {"pothole": 2}

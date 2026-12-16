from src.tracker import Track, VehicleTracker


def make_track(track_id, bbox):
    track = Track(
        track_id=track_id,
        bbox=bbox,
        class_id=3,
        class_name="motorcycle",
        confidence=0.9,
        min_hits=1
    )
    track.is_confirmed = True
    track.state = "confirmed"
    return track


def test_duplicate_track_retired_after_three_frames():
    tracker = VehicleTracker(duplicate_confirm_frames=3)

    tracker.tracks = [
        make_track(1, [100, 100, 200, 200]),
        make_track(2, [102, 102, 202, 202])
    ]

    assert tracker._find_duplicate_tracks({0}, {1}) == set()
    assert tracker._find_duplicate_tracks({0}, {1}) == set()
    assert tracker._find_duplicate_tracks({0}, {1}) == {2}


def test_separate_tracks_are_not_retired():
    tracker = VehicleTracker()

    tracker.tracks = [
        make_track(1, [100, 100, 200, 200]),
        make_track(2, [250, 250, 350, 350])
    ]

    result = tracker._find_duplicate_tracks({0}, {1})

    assert result == set()


def test_duplicate_evidence_resets_when_overlap_breaks():
    tracker = VehicleTracker(duplicate_confirm_frames=3)

    tracker.tracks = [
        make_track(1, [100, 100, 200, 200]),
        make_track(2, [102, 102, 202, 202])
    ]

    tracker._find_duplicate_tracks({0}, {1})
    tracker._find_duplicate_tracks({0}, {1})

    tracker.tracks[1].bbox = [300, 300, 400, 400]

    result = tracker._find_duplicate_tracks({0}, {1})

    assert result == set()
    assert tracker.duplicate_evidence == {}

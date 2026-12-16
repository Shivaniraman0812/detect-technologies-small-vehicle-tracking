import unittest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.tracker import VehicleTracker, Track


def detection(x, y, width=40, height=30):
    return {
        "bbox": [x, y, x + width, y + height],
        "class_id": 3,
        "class_name": "motorcycle",
        "confidence": 0.90,
        "appearance": None
    }


class TestVehicleTracker(unittest.TestCase):

    def test_track_creation(self):
        tracker = VehicleTracker()
        results = tracker.update([detection(100, 100)])

        self.assertEqual(len(tracker.tracks), 1)
        self.assertEqual(tracker.tracks[0].track_id, 1)
        self.assertEqual(tracker.tracks[0].hits, 1)

    def test_track_confirmation(self):
        tracker = VehicleTracker(min_hits=3)

        tracker.update([detection(100, 100)])
        tracker.update([detection(102, 100)])
        results = tracker.update([detection(104, 100)])

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["track_id"], 1)
        self.assertTrue(results[0]["confirmed"])

    def test_id_continuity_during_movement(self):
        tracker = VehicleTracker(min_hits=2)

        observed_ids = []

        for x in [100, 105, 110, 115, 120]:
            results = tracker.update([detection(x, 100)])

            if results:
                observed_ids.append(results[0]["track_id"])

        self.assertTrue(observed_ids)
        self.assertEqual(set(observed_ids), {1})

    def test_track_recovery_after_missed_detection(self):
        tracker = VehicleTracker(min_hits=2, max_age=5)

        tracker.update([detection(100, 100)])
        tracker.update([detection(105, 100)])

        self.assertEqual(len(tracker.tracks), 1)
        original_id = tracker.tracks[0].track_id

        tracker.update([])

        results = tracker.update([detection(115, 100)])

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["track_id"], original_id)



    def test_track_recovery_after_one_second_occlusion(self):
        tracker = VehicleTracker(min_hits=2, max_age=12)

        # Establish a stable rightward trajectory at 10 FPS.
        tracker.update([detection(100, 100)])
        tracker.update([detection(108, 100)])
        original_id = tracker.tracks[0].track_id

        # One second of missed detections (10 frames).
        for _ in range(10):
            tracker.update([])

        # The same vehicle reappears near its predicted position.
        results = tracker.update([detection(196, 100)])

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["track_id"], original_id)

    def test_intermittent_hits_do_not_confirm_track(self):
        tracker = VehicleTracker(min_hits=3, max_age=5)

        tracker.update([detection(100, 100)])
        tracker.update([])
        tracker.update([detection(102, 100)])
        tracker.update([])
        results = tracker.update([detection(104, 100)])

        self.assertEqual(results, [])
        self.assertEqual(len(tracker.tracks), 1)
        self.assertFalse(tracker.tracks[0].confirmed)

    def test_track_deletion_after_max_age(self):
        tracker = VehicleTracker(min_hits=1, max_age=2)

        tracker.update([detection(100, 100)])
        self.assertEqual(len(tracker.tracks), 1)

        tracker.update([])
        tracker.update([])
        tracker.update([])

        self.assertEqual(len(tracker.tracks), 0)


    def test_stationary_vehicle_keeps_id_when_it_starts_moving(self):
        tracker = VehicleTracker(min_hits=2, max_age=10)

        stationary = detection(100, 100)
        stationary["is_moving"] = False

        # Confirm an internal identity while keeping it out of output.
        tracker.update([stationary.copy()])
        hidden_results = tracker.update([stationary.copy()])
        self.assertEqual(hidden_results, [])
        self.assertEqual(len(tracker.tracks), 1)
        original_id = tracker.tracks[0].track_id

        # It begins moving; the same track should become visible.
        moving = detection(105, 100)
        moving["is_moving"] = True
        results = tracker.update([moving])

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["track_id"], original_id)

        # It stops again, then restarts: identity must remain unchanged.
        stopped = detection(105, 100)
        stopped["is_moving"] = False
        self.assertEqual(tracker.update([stopped]), [])

        restarted = detection(110, 100)
        restarted["is_moving"] = True
        results = tracker.update([restarted])

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["track_id"], original_id)


if __name__ == "__main__":
    unittest.main(verbosity=2)

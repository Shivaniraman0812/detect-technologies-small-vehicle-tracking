import unittest

from src.motion_filter import MovingVehicleFilter


def make_detection(x, y=100):
    return {
        "bbox": [x, y, x + 30, y + 25],
        "class_id": 3,
        "class_name": "motorcycle",
        "confidence": 0.95,
    }


class TestMovingVehicleFilter(unittest.TestCase):

    def test_stationary_vehicle_is_rejected(self):
        motion_filter = MovingVehicleFilter()

        accepted_count = 0
        positions = [100, 101, 100, 101, 100, 101, 100, 101, 100, 101]

        for x in positions:
            accepted = motion_filter.update([make_detection(x)], None)
            accepted_count += len(accepted)

        self.assertEqual(accepted_count, 0)

    def test_moving_vehicle_is_accepted(self):
        motion_filter = MovingVehicleFilter()

        accepted_count = 0
        positions = [100, 110, 120, 130, 140, 150, 160, 170]

        for x in positions:
            accepted = motion_filter.update([make_detection(x)], None)
            accepted_count += len(accepted)

        self.assertGreater(accepted_count, 0)

    def test_vehicle_is_rejected_after_stopping(self):
        motion_filter = MovingVehicleFilter()

        positions = [100, 110, 120, 130, 140, 140, 140, 140, 140, 140, 140, 140]
        accepted_counts = []

        for x in positions:
            accepted = motion_filter.update([make_detection(x)], None)
            accepted_counts.append(len(accepted))

        self.assertGreater(sum(accepted_counts[:5]), 0)
        self.assertEqual(accepted_counts[-2:], [0, 0])


    def test_filter_marks_stationary_and_moving_without_losing_detection(self):
        motion_filter = MovingVehicleFilter()
        stationary_detection = make_detection(100)
        accepted = motion_filter.update([stationary_detection], None)

        self.assertEqual(accepted, [])
        self.assertIn("is_moving", stationary_detection)
        self.assertFalse(stationary_detection["is_moving"])

        latest = None
        for x in [110, 120, 130, 140, 150]:
            latest = make_detection(x)
            motion_filter.update([latest], None)

        self.assertTrue(latest["is_moving"])
        self.assertIn("motion_candidate_id", latest)


if __name__ == "__main__":
    unittest.main()

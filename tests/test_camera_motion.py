import unittest
import numpy as np

from src.motion_filter import MovingVehicleFilter


class TestCameraMotionFilter(unittest.TestCase):

    def test_stationary_vehicle_with_moving_camera(self):
        motion_filter = MovingVehicleFilter()

        accepted_count = 0

        # Stationary vehicle appears to shift because
        # the camera moves 5 pixels to the right per frame.
        for frame in range(12):
            x = 100 + (frame * 5)

            detection = {
                "bbox": [x, 100, x + 30, 125],
                "class_id": 3,
                "class_name": "motorcycle",
                "confidence": 0.95
            }

            camera_transform = np.array([
                [1.0, 0.0, 5.0],
                [0.0, 1.0, 0.0]
            ])

            if frame == 0:
                camera_transform = np.eye(2, 3)

            accepted = motion_filter.update(
                [detection],
                camera_transform
            )

            accepted_count += len(accepted)

        self.assertEqual(accepted_count, 0)


if __name__ == "__main__":
    unittest.main()

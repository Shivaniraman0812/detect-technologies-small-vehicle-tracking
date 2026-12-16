import unittest
import numpy as np

from src.motion_filter import MovingVehicleFilter


class TestOcclusionWithCameraMotion(unittest.TestCase):

    def test_stationary_vehicle_reappears_after_occlusion(self):
        motion_filter = MovingVehicleFilter()

        accepted_count = 0

        # Frame 0: initial detection.
        # Frame 1: vehicle temporarily disappears.
        # Frames 2-9: vehicle reappears while camera continues moving.
        for frame in range(10):

            camera_transform = np.array([
                [1.0, 0.0, 5.0],
                [0.0, 1.0, 0.0]
            ])

            if frame == 0:
                camera_transform = np.eye(2, 3)

            detections = []

            if frame != 1:
                x = 100 + frame * 5

                detections = [{
                    "bbox": [x, 100, x + 30, 125],
                    "class_id": 3,
                    "class_name": "motorcycle",
                    "confidence": 0.95
                }]

            accepted = motion_filter.update(
                detections,
                camera_transform
            )

            accepted_count += len(accepted)

        self.assertEqual(accepted_count, 0)
        self.assertEqual(len(motion_filter.candidates), 1)


if __name__ == "__main__":
    unittest.main()

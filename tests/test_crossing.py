import unittest
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.tracker import VehicleTracker


def make_appearance(index):
    histogram = np.zeros(384, dtype=np.float32)
    histogram[index] = 1.0
    return histogram


APPEARANCE_A = make_appearance(10)
APPEARANCE_B = make_appearance(200)


def detection(x, appearance):
    return {
        "bbox": [x, 100, x + 30, 125],
        "class_id": 3,
        "class_name": "motorcycle",
        "confidence": 0.95,
        "appearance": appearance
    }


class TestCrossingVehicles(unittest.TestCase):

    def test_ids_preserved_after_crossing(self):
        tracker = VehicleTracker(min_hits=2, max_age=5)

        # A moves right; B moves left.
        positions = [
            (100, 220),
            (120, 200),
            (140, 180),
            (160, 160),
            (180, 140),
            (200, 120),
            (220, 100)
        ]

        id_a = None
        id_b = None

        for x_a, x_b in positions:

            # Reverse detection order to avoid relying on input order.
            results = tracker.update([
                detection(x_b, APPEARANCE_B),
                detection(x_a, APPEARANCE_A)
            ])

            if id_a is None and len(results) == 2:
                by_position = sorted(
                    results,
                    key=lambda item: item["bbox"][0]
                )

                id_a = by_position[0]["track_id"]
                id_b = by_position[1]["track_id"]

        self.assertIsNotNone(id_a)
        self.assertIsNotNone(id_b)
        self.assertNotEqual(id_a, id_b)

        final_tracks = {
            track.track_id: track.bbox[0]
            for track in tracker.tracks
            if track.confirmed
        }

        self.assertIn(id_a, final_tracks)
        self.assertIn(id_b, final_tracks)

        # A must finish to the right of B.
        self.assertGreater(final_tracks[id_a], final_tracks[id_b])

        print("Motorcycle A ID:", id_a)
        print("Motorcycle B ID:", id_b)
        print("Final positions:", final_tracks)


if __name__ == "__main__":
    unittest.main(verbosity=2)

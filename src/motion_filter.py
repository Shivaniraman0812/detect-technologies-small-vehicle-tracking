
import numpy as np
from scipy.optimize import linear_sum_assignment


def bbox_center(bbox):
    x1, y1, x2, y2 = map(float, bbox)
    return np.array([(x1 + x2) / 2, (y1 + y2) / 2])


def transform_point(point, transform):
    point = np.asarray(point, dtype=np.float64)
    matrix = np.asarray(transform, dtype=np.float64)
    return matrix[:, :2] @ point + matrix[:, 2]


class MotionCandidate:
    def __init__(self, detection, candidate_id):
        self.candidate_id = candidate_id
        self.center = bbox_center(detection["bbox"])
        self.class_id = detection["class_id"]
        self.hits = 1
        self.age = 1
        self.missed = 0
        self.residual_history = []
        self.moving = False
        self.low_motion_windows = 0


class MovingVehicleFilter:
    """
    Validates vehicle movement using displacement relative
    to estimated camera motion.

    Uses a sliding window of movement vectors so small,
    alternating detection jitter does not accumulate.
    """

    def __init__(
        self,
        min_hits=4,
        motion_threshold=7.0,
        max_match_distance=65.0,
        max_missed=4,
        history_length=5,
        stop_windows=2
    ):
        self.min_hits = min_hits
        self.motion_threshold = motion_threshold
        self.max_match_distance = max_match_distance
        self.max_missed = max_missed
        self.history_length = history_length
        self.stop_windows = stop_windows

        self.candidates = []
        self.next_candidate_id = 1

    def update(self, detections, camera_transform=None):

        # Every raw detection is tracked internally; this flag controls
        # whether its confirmed track is visible in the output video.
        for detection in detections:
            detection["is_moving"] = False

        if camera_transform is None:
            camera_transform = np.eye(2, 3, dtype=np.float64)

        # Predict candidate centres in the current frame.
        predicted_centers = [
            transform_point(candidate.center, camera_transform)
            for candidate in self.candidates
        ]

        cost = np.full(
            (len(self.candidates), len(detections)),
            1e6,
            dtype=np.float64
        )

        # Build candidate-to-detection association costs.
        for i, candidate in enumerate(self.candidates):
            for j, detection in enumerate(detections):

                if candidate.class_id != detection["class_id"]:
                    continue

                center = bbox_center(detection["bbox"])
                distance = np.linalg.norm(
                    predicted_centers[i] - center
                )

                if distance <= self.max_match_distance:
                    cost[i, j] = distance

        matched_candidates = set()
        matched_detections = set()
        accepted_indices = set()

        if cost.size:
            rows, cols = linear_sum_assignment(cost)

            for i, j in zip(rows, cols):

                if cost[i, j] >= 1e6:
                    continue

                candidate = self.candidates[i]
                detection = detections[j]

                current_center = bbox_center(detection["bbox"])

                # Residual movement after camera compensation.
                residual_vector = (
                    current_center - predicted_centers[i]
                )

                candidate.residual_history.append(residual_vector)

                candidate.residual_history = (
                    candidate.residual_history[-self.history_length:]
                )

                candidate.center = current_center
                candidate.hits += 1
                candidate.age += 1
                candidate.missed = 0

                # Net displacement over the observation window.
                net_motion = float(
                    np.linalg.norm(
                        np.sum(candidate.residual_history, axis=0)
                    )
                )

                if (
                    candidate.hits >= self.min_hits
                    and len(candidate.residual_history) >= 2
                    and net_motion >= self.motion_threshold
                ):
                    candidate.moving = True
                    candidate.low_motion_windows = 0

                elif (
                    candidate.moving
                    and len(candidate.residual_history)
                    >= self.history_length
                ):
                    candidate.low_motion_windows += 1

                    if candidate.low_motion_windows >= self.stop_windows:
                        candidate.moving = False
                        candidate.low_motion_windows = 0

                matched_candidates.add(i)
                matched_detections.add(j)

                detection["is_moving"] = bool(candidate.moving)
                detection["motion_candidate_id"] = candidate.candidate_id

                if candidate.moving:
                    accepted_indices.add(j)

        # Advance unmatched candidates during short occlusions.
        for i, candidate in enumerate(self.candidates):
            if i not in matched_candidates:
                candidate.center = predicted_centers[i]
                candidate.missed += 1

                # Old residuals should not be reused after a gap.
                candidate.residual_history.clear()
                candidate.low_motion_windows = 0

        # Create candidates for unmatched detections.
        for j, detection in enumerate(detections):
            if j not in matched_detections:
                candidate = MotionCandidate(
                    detection,
                    self.next_candidate_id
                )
                self.candidates.append(candidate)
                detection["motion_candidate_id"] = candidate.candidate_id
                detection["is_moving"] = False
                self.next_candidate_id += 1

        # Remove candidates after too many consecutive missed frames.
        self.candidates = [
            candidate
            for candidate in self.candidates
            if candidate.missed <= self.max_missed
        ]

        return [
            detection
            for j, detection in enumerate(detections)
            if j in accepted_indices
        ]

    def reset(self):
        self.candidates.clear()
        self.next_candidate_id = 1

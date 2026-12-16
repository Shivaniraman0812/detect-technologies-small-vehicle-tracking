
import cv2
import numpy as np


class CameraMotionEstimator:
    """
    Estimates global frame-to-frame camera motion using
    background feature tracking and RANSAC.

    Returned affine transform maps points from the previous
    frame coordinate system into the current frame.
    """

    def __init__(
        self,
        max_corners=500,
        min_points=12,
        min_inliers=8,
        quality_level=0.01,
        min_distance=12,
        ransac_threshold=3.0,
    ):
        self.previous_gray = None
        self.max_corners = max_corners
        self.min_points = min_points
        self.min_inliers = min_inliers
        self.quality_level = quality_level
        self.min_distance = min_distance
        self.ransac_threshold = ransac_threshold

        self.last_success = False
        self.last_inliers = 0
        self.last_points = 0
        self.last_inlier_ratio = 0.0

        self.identity = np.eye(2, 3, dtype=np.float32)

    def _to_gray(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Mild blur reduces unstable optical-flow measurements.
        return cv2.GaussianBlur(gray, (3, 3), 0)

    def estimate(self, frame):
        current_gray = self._to_gray(frame)

        self.last_success = False
        self.last_inliers = 0
        self.last_points = 0
        self.last_inlier_ratio = 0.0

        if self.previous_gray is None:
            self.previous_gray = current_gray
            return self.identity.copy()

        previous_points = cv2.goodFeaturesToTrack(
            self.previous_gray,
            maxCorners=self.max_corners,
            qualityLevel=self.quality_level,
            minDistance=self.min_distance,
            blockSize=7
        )

        if previous_points is None or len(previous_points) < self.min_points:
            self.previous_gray = current_gray
            return self.identity.copy()

        current_points, status, errors = cv2.calcOpticalFlowPyrLK(
            self.previous_gray,
            current_gray,
            previous_points,
            None,
            winSize=(21, 21),
            maxLevel=3,
            criteria=(
                cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                30,
                0.01
            )
        )

        if current_points is None or status is None:
            self.previous_gray = current_gray
            return self.identity.copy()

        valid = status.reshape(-1) == 1

        old_pts = previous_points.reshape(-1, 2)[valid]
        new_pts = current_points.reshape(-1, 2)[valid]

        # Reject optical-flow points with large tracking error.
        if errors is not None:
            valid_errors = errors.reshape(-1)[valid]
            good_error = valid_errors < 30.0
            old_pts = old_pts[good_error]
            new_pts = new_pts[good_error]

        self.last_points = len(old_pts)

        if len(old_pts) < self.min_points:
            self.previous_gray = current_gray
            return self.identity.copy()

        transform, inlier_mask = cv2.estimateAffinePartial2D(
            old_pts,
            new_pts,
            method=cv2.RANSAC,
            ransacReprojThreshold=self.ransac_threshold,
            maxIters=3000,
            confidence=0.99,
            refineIters=10
        )

        # Always advance the reference frame, including fallback cases.
        self.previous_gray = current_gray

        if transform is None or inlier_mask is None:
            return self.identity.copy()

        inliers = int(inlier_mask.sum())
        ratio = inliers / max(len(old_pts), 1)

        self.last_inliers = inliers
        self.last_inlier_ratio = ratio

        if inliers < self.min_inliers or ratio < 0.25:
            return self.identity.copy()

        transform = transform.astype(np.float32)

        linear = transform[:, :2]
        tx, ty = transform[:, 2]

        scale = float(np.sqrt(abs(np.linalg.det(linear))))
        translation = float(np.hypot(tx, ty))
        rotation = float(np.degrees(np.arctan2(linear[1, 0], linear[0, 0])))

        # Reject implausible single-frame estimates.
        if not (0.85 <= scale <= 1.18):
            return self.identity.copy()

        if translation > 120.0:
            return self.identity.copy()

        if abs(rotation) > 8.0:
            return self.identity.copy()

        self.last_success = True
        return transform

    def reset(self):
        self.previous_gray = None
        self.last_success = False
        self.last_inliers = 0
        self.last_points = 0
        self.last_inlier_ratio = 0.0

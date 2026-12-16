
import numpy as np


class KalmanBoxFilter:
    """
    Numerically stable constant-velocity Kalman filter for vehicle tracking.

    State:
        [cx, cy, width, height, vx, vy, vw, vh]

    Measurement:
        [cx, cy, width, height]

    Features:
        - Constant-velocity motion prediction.
        - Uncertainty-aware Mahalanobis distance.
        - Optional camera-motion compensation.
        - Joseph-form covariance update.
        - Covariance symmetry and positive-semidefinite protection.
        - Protection against invalid measurements and numerical errors.
    """

    STATE_DIM = 8
    MEASUREMENT_DIM = 4
    MIN_SIZE = 1.0

    def __init__(self, bbox):

        measurement = self._measurement_from_bbox(bbox)

        self.x = np.zeros(self.STATE_DIM, dtype=np.float64)
        self.x[:4] = measurement

        # Constant-velocity transition matrix.
        self.F = np.eye(self.STATE_DIM, dtype=np.float64)

        for i in range(4):
            self.F[i, i + 4] = 1.0

        # Measurement matrix.
        self.H = np.zeros(
            (self.MEASUREMENT_DIM, self.STATE_DIM),
            dtype=np.float64
        )
        self.H[:4, :4] = np.eye(4)

        # Initial state uncertainty.
        self.P = np.diag([
            10.0, 10.0, 10.0, 10.0,
            100.0, 100.0, 25.0, 25.0
        ]).astype(np.float64)

        # Process noise.
        self.Q = np.diag([
            2.0, 2.0, 1.0, 1.0,
            4.0, 4.0, 1.0, 1.0
        ]).astype(np.float64)

        # Measurement noise.
        self.R = np.diag([
            10.0, 10.0, 15.0, 15.0
        ]).astype(np.float64)

        self.identity = np.eye(
            self.STATE_DIM,
            dtype=np.float64
        )

        self.last_innovation_distance = None

        self._stabilize_covariance()

    @classmethod
    def _measurement_from_bbox(cls, bbox):
        """
        Convert [x1, y1, x2, y2] into [cx, cy, width, height].
        """

        values = np.asarray(bbox, dtype=np.float64).reshape(-1)

        if values.size != 4:
            raise ValueError(
                "Bounding box must contain exactly four values."
            )

        if not np.all(np.isfinite(values)):
            raise ValueError(
                "Bounding box contains invalid numeric values."
            )

        x1, y1, x2, y2 = values

        width = max(float(x2 - x1), cls.MIN_SIZE)
        height = max(float(y2 - y1), cls.MIN_SIZE)

        return np.array([
            (x1 + x2) / 2.0,
            (y1 + y2) / 2.0,
            width,
            height
        ], dtype=np.float64)

    def _stabilize_covariance(self):
        """
        Keep covariance symmetric and positive semidefinite.

        This prevents numerical instability during repeated predictions.
        """

        self.P = 0.5 * (self.P + self.P.T)

        if not np.all(np.isfinite(self.P)):
            raise FloatingPointError(
                "Kalman covariance became non-finite."
            )

        eigenvalues, eigenvectors = np.linalg.eigh(self.P)

        eigenvalues = np.maximum(eigenvalues, 1e-9)

        self.P = (
            eigenvectors
            @ np.diag(eigenvalues)
            @ eigenvectors.T
        )

        self.P = 0.5 * (self.P + self.P.T)

    def predict(self, camera_transform=None):
        """
        Predict the next vehicle position.

        camera_transform:
            Optional 2x3 affine transformation estimated from
            background camera motion.
        """

        self.x = self.F @ self.x

        self.P = (
            self.F @ self.P @ self.F.T
            + self.Q
        )

        if camera_transform is not None:
            self.apply_camera_motion(camera_transform)

        self.x[2:4] = np.maximum(
            self.x[2:4],
            self.MIN_SIZE
        )

        self._stabilize_covariance()

        return self.get_bbox()

    def apply_camera_motion(self, transform):
        """
        Apply camera movement compensation to the predicted state.

        The affine transformation is applied to:
            - Vehicle centre.
            - Centre velocity.
            - Approximate vehicle scale.
            - State covariance.

        Width and height use the geometric mean of affine scale.
        This is an approximation for small vehicles under mild
        camera transformations.
        """

        matrix = np.asarray(
            transform,
            dtype=np.float64
        )

        if matrix.shape != (2, 3):
            raise ValueError(
                "Camera transform must have shape (2, 3)."
            )

        if not np.all(np.isfinite(matrix)):
            return

        linear = matrix[:, :2]
        translation = matrix[:, 2]

        determinant = float(np.linalg.det(linear))

        # Ignore degenerate transformations.
        if not np.isfinite(determinant) or abs(determinant) < 1e-8:
            return

        scale = np.sqrt(abs(determinant))

        if not np.isfinite(scale) or scale < 0.1 or scale > 10.0:
            return

        # Transform vehicle centre.
        self.x[:2] = (
            linear @ self.x[:2]
            + translation
        )

        # Transform centre velocity.
        self.x[4:6] = (
            linear @ self.x[4:6]
        )

        # Approximate scale changes.
        self.x[2:4] *= scale
        self.x[6:8] *= scale

        # Propagate uncertainty through the transformation.
        transform_matrix = np.eye(
            self.STATE_DIM,
            dtype=np.float64
        )

        transform_matrix[:2, :2] = linear
        transform_matrix[4:6, 4:6] = linear

        transform_matrix[2, 2] = scale
        transform_matrix[3, 3] = scale
        transform_matrix[6, 6] = scale
        transform_matrix[7, 7] = scale

        self.P = (
            transform_matrix
            @ self.P
            @ transform_matrix.T
        )

        self._stabilize_covariance()

    def innovation_statistics(self, bbox):
        """
        Calculate measurement residual and innovation covariance.

        Used by association.py for Mahalanobis-distance gating.
        """

        measurement = self._measurement_from_bbox(bbox)

        residual = (
            measurement
            - self.H @ self.x
        )

        S = (
            self.H @ self.P @ self.H.T
            + self.R
        )

        S = 0.5 * (S + S.T)

        return residual, S

    def mahalanobis_distance(self, bbox):
        """
        Return squared Mahalanobis distance.

        Lower values indicate a detection is more consistent
        with the predicted vehicle position.
        """

        residual, S = self.innovation_statistics(bbox)

        try:
            solution = np.linalg.solve(S, residual)

            distance = float(
                residual @ solution
            )

        except np.linalg.LinAlgError:
            return float("inf")

        if not np.isfinite(distance):
            return float("inf")

        distance = max(distance, 0.0)

        self.last_innovation_distance = distance

        return distance

    def update(self, bbox):
        """
        Correct the predicted state using a new detection.
        """

        measurement = self._measurement_from_bbox(bbox)

        residual = (
            measurement
            - self.H @ self.x
        )

        S = (
            self.H @ self.P @ self.H.T
            + self.R
        )

        S = 0.5 * (S + S.T)

        try:
            # Solve instead of explicitly calculating inverse(S).
            K = np.linalg.solve(
                S,
                self.H @ self.P
            ).T

        except np.linalg.LinAlgError:
            return

        updated_state = (
            self.x
            + K @ residual
        )

        if not np.all(np.isfinite(updated_state)):
            return

        self.x = updated_state

        # Joseph-form covariance update.
        I_KH = (
            self.identity
            - K @ self.H
        )

        self.P = (
            I_KH @ self.P @ I_KH.T
            + K @ self.R @ K.T
        )

        self.x[2:4] = np.maximum(
            self.x[2:4],
            self.MIN_SIZE
        )

        self._stabilize_covariance()

    def get_bbox(self):
        """
        Convert the current Kalman state into [x1, y1, x2, y2].
        """

        cx, cy, width, height = self.x[:4]

        width = max(float(width), self.MIN_SIZE)
        height = max(float(height), self.MIN_SIZE)

        return [
            float(cx - width / 2.0),
            float(cy - height / 2.0),
            float(cx + width / 2.0),
            float(cy + height / 2.0)
        ]


import cv2
import numpy as np


def extract_appearance(frame, bbox):
    """
    Extract a colour-based appearance descriptor
    using a 24 x 16 HSV histogram.

    Returns a normalized 384-dimensional feature vector.
    """

    height, width = frame.shape[:2]

    x1, y1, x2, y2 = map(int, bbox)

    x1 = max(0, min(x1, width - 1))
    y1 = max(0, min(y1, height - 1))
    x2 = max(0, min(x2, width))
    y2 = max(0, min(y2, height))

    if x2 <= x1 or y2 <= y1:
        return None

    crop = frame[y1:y2, x1:x2]

    if crop.size == 0:
        return None

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)

    mask = cv2.inRange(
        hsv,
        np.array([0, 30, 20]),
        np.array([180, 255, 255])
    )

    histogram = cv2.calcHist(
        [hsv],
        [0, 1],
        mask,
        [24, 16],
        [0, 180, 0, 256]
    )

    if histogram is None or histogram.sum() == 0:
        return None

    cv2.normalize(
        histogram,
        histogram,
        alpha=1.0,
        norm_type=cv2.NORM_L1
    )

    return histogram.flatten().astype(np.float32)


def appearance_distance(hist_a, hist_b):
    """
    Calculate Bhattacharyya distance between
    two appearance descriptors.

    0 = very similar
    1 = very different
    """

    if hist_a is None or hist_b is None:
        return 1.0

    distance = cv2.compareHist(
        hist_a.astype(np.float32),
        hist_b.astype(np.float32),
        cv2.HISTCMP_BHATTACHARYYA
    )

    return float(np.clip(distance, 0.0, 1.0))


def update_appearance(old_hist, new_hist, alpha=0.1):
    """
    Update a track's appearance descriptor
    using an exponential moving average.
    """

    if new_hist is None:
        return old_hist

    if old_hist is None:
        return new_hist.copy()

    updated = (
        (1.0 - alpha) * old_hist
        + alpha * new_hist
    )

    total = updated.sum()

    if total > 0:
        updated /= total

    return updated.astype(np.float32)

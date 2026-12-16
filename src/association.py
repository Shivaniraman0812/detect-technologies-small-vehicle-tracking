
import numpy as np
from scipy.optimize import linear_sum_assignment

from .appearance import appearance_distance


def calculate_iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    intersection = (
        max(0.0, ix2 - ix1) *
        max(0.0, iy2 - iy1)
    )

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0


def box_center(box):
    return np.array([
        (box[0] + box[2]) / 2.0,
        (box[1] + box[3]) / 2.0
    ], dtype=float)


def center_distance(box_a, box_b):
    return float(np.linalg.norm(box_center(box_a) - box_center(box_b)))


def box_diagonal(box):
    width = max(1.0, box[2] - box[0])
    height = max(1.0, box[3] - box[1])
    return float(np.hypot(width, height))


def associate_detections(
    predicted_boxes,
    track_class_ids,
    detections,
    track_appearances=None,
    track_filters=None,
    max_center_distance=120.0,
    max_mahalanobis=16.0,
    max_cost=0.85,
    diagnostics=None,
    track_missed_frames=None
):
    """
    Associate detections using Kalman motion, geometry,
    appearance and Hungarian assignment.

    track_missed_frames contains the number of frames each
    track was missing BEFORE the current prediction step.
    """

    num_tracks = len(predicted_boxes)
    num_detections = len(detections)

    if diagnostics is not None:
        diagnostics.clear()
        diagnostics.update({
            "spatial_rejections": 0,
            "mahalanobis_rejections": 0,
            "appearance_rejections": 0,
            "cost_rejections": 0,
            "class_mismatches": 0,
            "matches": [],
            "unmatched_tracks": [],
            "unmatched_detections": [],
            "pair_events": []
        })

    if num_tracks == 0:
        result = ([], [], list(range(num_detections)))
        if diagnostics is not None:
            diagnostics["unmatched_detections"] = result[2]
        return result

    if num_detections == 0:
        result = ([], list(range(num_tracks)), [])
        if diagnostics is not None:
            diagnostics["unmatched_tracks"] = result[1]
        return result

    if track_appearances is None:
        track_appearances = [None] * num_tracks

    if track_filters is None:
        track_filters = [None] * num_tracks

    if track_missed_frames is None:
        track_missed_frames = [0] * num_tracks

    if len(track_filters) != num_tracks:
        raise ValueError("Number of Kalman filters must match tracks.")

    if len(track_appearances) != num_tracks:
        raise ValueError("Number of appearances must match tracks.")

    if len(track_missed_frames) != num_tracks:
        raise ValueError("Number of missed-frame values must match tracks.")

    unmatched_cost = max_cost
    invalid_cost = 1e6

    cost_matrix = np.full(
        (num_tracks, num_detections + num_tracks),
        invalid_cost,
        dtype=float
    )

    for track_index, predicted_box in enumerate(predicted_boxes):

        predicted_scale = box_diagonal(predicted_box)

        missed_frames = max(
            0, int(track_missed_frames[track_index])
        )

        base_distance_gate = max(
            45.0,
            min(max_center_distance, predicted_scale * 2.5)
        )

        # Widen the spatial gate for a confirmed track that has been
        # temporarily occluded. The Mahalanobis and appearance gates below
        # still constrain the match, so this is not a geometry-only match.
        recovery_scale = 1.0 + 0.12 * min(missed_frames, 8)
        distance_gate = min(
            max_center_distance,
            base_distance_gate * recovery_scale
        )

        # Relax uncertainty gating gradually during a short occlusion.
        # Appearance and class checks remain active.
        adaptive_gate = max_mahalanobis * (
            1.0 + 0.075 * min(missed_frames, 8)
        )

        kalman = track_filters[track_index]

        for detection_index, detection in enumerate(detections):

            detected_box = detection["bbox"]

            event = {
                "track_index": track_index,
                "detection_index": detection_index,
                "result": "candidate",
                "predicted_box": [float(v) for v in predicted_box],
                "detected_box": [float(v) for v in detected_box],
                "missed_frames": missed_frames,
                "mahalanobis_gate": float(adaptive_gate)
            }

            if track_class_ids[track_index] != detection["class_id"]:
                event["result"] = "class_mismatch"

                if diagnostics is not None:
                    diagnostics["class_mismatches"] += 1
                    diagnostics["pair_events"].append(event)

                continue

            iou = calculate_iou(predicted_box, detected_box)
            distance = center_distance(predicted_box, detected_box)

            event["iou"] = float(iou)
            event["center_distance"] = float(distance)
            event["distance_gate"] = float(distance_gate)

            if distance > distance_gate and iou < 0.05:
                event["result"] = "spatial_gate"

                if diagnostics is not None:
                    diagnostics["spatial_rejections"] += 1
                    diagnostics["pair_events"].append(event)

                continue

            normalized_distance = min(
                distance / distance_gate, 1.0
            )

            detected_scale = box_diagonal(detected_box)

            scale_ratio = (
                min(predicted_scale, detected_scale)
                / max(predicted_scale, detected_scale)
            )

            scale_penalty = 1.0 - scale_ratio

            if kalman is not None:
                mahalanobis = kalman.mahalanobis_distance(
                    detected_box
                )

                event["mahalanobis"] = float(mahalanobis)

                if mahalanobis > adaptive_gate:
                    event["result"] = "mahalanobis_gate"

                    if diagnostics is not None:
                        diagnostics["mahalanobis_rejections"] += 1
                        diagnostics["pair_events"].append(event)

                    continue

                normalized_motion = min(
                    mahalanobis / adaptive_gate, 1.0
                )
            else:
                normalized_motion = normalized_distance

            old_appearance = track_appearances[track_index]
            new_appearance = detection.get("appearance")

            if old_appearance is not None and new_appearance is not None:

                visual_distance = appearance_distance(
                    old_appearance, new_appearance
                )

                event["appearance_distance"] = float(visual_distance)

                if visual_distance > 0.90 and iou < 0.05:
                    event["result"] = "appearance_gate"

                    if diagnostics is not None:
                        diagnostics["appearance_rejections"] += 1
                        diagnostics["pair_events"].append(event)

                    continue

                cost = (
                    0.35 * normalized_motion
                    + 0.30 * (1.0 - iou)
                    + 0.20 * normalized_distance
                    + 0.10 * scale_penalty
                    + 0.05 * visual_distance
                )

            else:
                cost = (
                    0.40 * normalized_motion
                    + 0.30 * (1.0 - iou)
                    + 0.20 * normalized_distance
                    + 0.10 * scale_penalty
                )

            event["cost"] = float(cost)

            if cost < unmatched_cost:
                cost_matrix[track_index, detection_index] = cost
                event["result"] = "eligible"
            else:
                event["result"] = "cost_gate"

                if diagnostics is not None:
                    diagnostics["cost_rejections"] += 1

            if diagnostics is not None:
                diagnostics["pair_events"].append(event)

        cost_matrix[
            track_index,
            num_detections + track_index
        ] = unmatched_cost

    rows, columns = linear_sum_assignment(cost_matrix)

    matches = []
    used_tracks = set()
    used_detections = set()

    for row, column in zip(rows, columns):

        if column >= num_detections:
            continue

        if cost_matrix[row, column] >= unmatched_cost:
            continue

        matches.append((int(row), int(column)))
        used_tracks.add(int(row))
        used_detections.add(int(column))

    unmatched_tracks = [
        i for i in range(num_tracks)
        if i not in used_tracks
    ]

    unmatched_detections = [
        i for i in range(num_detections)
        if i not in used_detections
    ]

    if diagnostics is not None:
        diagnostics["matches"] = matches
        diagnostics["unmatched_tracks"] = unmatched_tracks
        diagnostics["unmatched_detections"] = unmatched_detections

    return matches, unmatched_tracks, unmatched_detections

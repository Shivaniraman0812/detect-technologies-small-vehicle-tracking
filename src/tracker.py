
from dataclasses import dataclass, field

from .kalman_filter import KalmanBoxFilter
from .association import associate_detections
from .appearance import update_appearance, appearance_distance


@dataclass
class Track:
    track_id: int
    bbox: list
    class_id: int
    class_name: str
    confidence: float

    appearance: object = None

    min_hits: int = 3
    hits: int = 1
    age: int = 1
    time_since_update: int = 0
    hit_streak: int = 1

    is_confirmed: bool = False
    state: str = "tentative"
    is_moving: bool = True

    kalman: KalmanBoxFilter = field(init=False)

    def __post_init__(self):
        self.kalman = KalmanBoxFilter(self.bbox)

    def predict(self, camera_transform=None):
        self.bbox = self.kalman.predict(camera_transform)
        self.age += 1
        self.time_since_update += 1
        return self.bbox

    def update(self, detection):
        self.kalman.update(detection["bbox"])
        self.bbox = self.kalman.get_bbox()
        self.confidence = detection["confidence"]
        self.is_moving = bool(detection.get("is_moving", True))

        self.appearance = update_appearance(
            self.appearance,
            detection.get("appearance"),
            alpha=0.05
        )

        self.hits += 1
        self.hit_streak += 1
        self.time_since_update = 0

        # Confirm only after consecutive observations. Cumulative hits can
        # otherwise confirm a fragmented/noisy detection track.
        if self.hit_streak >= self.min_hits:
            self.is_confirmed = True
            self.state = "confirmed"

    def mark_missed(self):
        self.hit_streak = 0

        if self.is_confirmed:
            self.state = "lost"

    @property
    def confirmed(self):
        return self.is_confirmed

    def to_dict(self):
        return {
            "track_id": self.track_id,
            "bbox": self.bbox,
            "class_id": self.class_id,
            "class_name": self.class_name,
            "confidence": self.confidence,
            "confirmed": self.confirmed,
            "state": self.state,
            "time_since_update": self.time_since_update,
            "is_moving": self.is_moving
        }


class VehicleTracker:
    def __init__(
        self,
        max_age=10,
        min_hits=3,
        max_center_distance=120.0,
        duplicate_iou_threshold=0.80,
        duplicate_confirm_frames=3,
        duplicate_detection_overlap=0.80,
        duplicate_detection_max_area_ratio=2.5
    ):
        self.max_age = max_age
        self.min_hits = min_hits
        self.max_center_distance = max_center_distance

        self.duplicate_iou_threshold = duplicate_iou_threshold
        self.duplicate_confirm_frames = duplicate_confirm_frames
        self.duplicate_detection_overlap = duplicate_detection_overlap
        self.duplicate_detection_max_area_ratio = (
            duplicate_detection_max_area_ratio
        )

        self.duplicate_evidence = {}

        self.tracks = []
        self.next_track_id = 1
        self.frame_count = 0

        self.association_stats = {
            "spatial_rejections": 0,
            "mahalanobis_rejections": 0,
            "appearance_rejections": 0,
            "cost_rejections": 0,
            "class_mismatches": 0,
            "matched_pairs": 0,
            "recovery_matches": 0,
            "unmatched_tracks": 0,
            "unmatched_detections": 0,
            "new_tracks": 0,
            "duplicate_tracks_retired": 0
        }

    @staticmethod
    def _box_overlap_over_smaller(box_a, box_b):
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

        area_a = (
            max(0.0, ax2 - ax1) *
            max(0.0, ay2 - ay1)
        )

        area_b = (
            max(0.0, bx2 - bx1) *
            max(0.0, by2 - by1)
        )

        smaller_area = min(area_a, area_b)

        if smaller_area <= 0.0:
            return 0.0

        return intersection / smaller_area

    @staticmethod
    def _box_center_distance(box_a, box_b):
        center_a_x = (box_a[0] + box_a[2]) / 2.0
        center_a_y = (box_a[1] + box_a[3]) / 2.0

        center_b_x = (box_b[0] + box_b[2]) / 2.0
        center_b_y = (box_b[1] + box_b[3]) / 2.0

        return (
            (center_a_x - center_b_x) ** 2 +
            (center_a_y - center_b_y) ** 2
        ) ** 0.5

    @staticmethod
    def _box_scale(box):
        width = max(0.0, box[2] - box[0])
        height = max(0.0, box[3] - box[1])
        return (width * height) ** 0.5

    @staticmethod
    def _box_area(box):
        return (
            max(0.0, box[2] - box[0]) *
            max(0.0, box[3] - box[1])
        )

    def _deduplicate_detections(self, detections):
        """
        Remove nested same-class detections only when their appearance
        descriptors are sufficiently similar.

        Keeps the larger rider-inclusive box.
        """

        if len(detections) < 2:
            return detections

        ordered = sorted(
            enumerate(detections),
            key=lambda item: self._box_area(item[1]["bbox"]),
            reverse=True
        )

        kept = []
        suppressed_indices = set()

        for original_index, candidate in ordered:

            if original_index in suppressed_indices:
                continue

            candidate_box = candidate["bbox"]
            candidate_area = self._box_area(candidate_box)

            for other_index, other in ordered:

                if other_index == original_index:
                    continue

                if other_index in suppressed_indices:
                    continue

                if other["class_id"] != candidate["class_id"]:
                    continue

                candidate_appearance = candidate.get("appearance")
                other_appearance = other.get("appearance")

                # Never merge based on geometry alone.
                if (
                    candidate_appearance is None
                    or other_appearance is None
                ):
                    continue

                visual_distance = appearance_distance(
                    candidate_appearance,
                    other_appearance
                )

                # Different-looking vehicles must remain separate.
                if visual_distance > 0.45:
                    continue

                other_box = other["bbox"]
                other_area = self._box_area(other_box)

                if min(candidate_area, other_area) <= 0:
                    continue

                overlap = self._box_overlap_over_smaller(
                    candidate_box,
                    other_box
                )

                if overlap < self.duplicate_detection_overlap:
                    continue

                area_ratio = (
                    max(candidate_area, other_area) /
                    min(candidate_area, other_area)
                )

                if area_ratio > self.duplicate_detection_max_area_ratio:
                    continue

                smaller_scale = min(
                    self._box_scale(candidate_box),
                    self._box_scale(other_box)
                )

                center_distance = self._box_center_distance(
                    candidate_box,
                    other_box
                )

                if center_distance > max(20.0, 0.75 * smaller_scale):
                    continue

                suppressed_indices.add(other_index)

            kept.append(candidate)

        removed = len(detections) - len(kept)

        if removed:
            self._detection_dedup_occurred = True

            print(
                f"[DETECTION DEDUP] Frame {self.frame_count}: "
                f"suppressed {removed} nested duplicate detection(s)"
            )

        return kept

    def _accumulate_diagnostics(self, diagnostics):
        for key in (
            "spatial_rejections",
            "mahalanobis_rejections",
            "appearance_rejections",
            "cost_rejections",
            "class_mismatches"
        ):
            self.association_stats[key] += diagnostics.get(key, 0)

    def _find_duplicate_tracks(
        self,
        matched_track_indices,
        unmatched_track_indices
    ):
        current_evidence = set()
        tracks_to_retire = set()

        for unmatched_index in unmatched_track_indices:

            if unmatched_index >= len(self.tracks):
                continue

            unmatched_track = self.tracks[unmatched_index]

            if not unmatched_track.confirmed:
                continue

            for matched_index in matched_track_indices:

                if matched_index >= len(self.tracks):
                    continue

                matched_track = self.tracks[matched_index]

                if not matched_track.confirmed:
                    continue

                if unmatched_track.track_id == matched_track.track_id:
                    continue

                if unmatched_track.class_id != matched_track.class_id:
                    continue

                # Appearance is a safety gate when descriptors exist.
                # If both are missing (as in geometry-only unit tests),
                # continue to the strict overlap and centre-distance checks.
                # If only one is missing, do not merge: evidence is incomplete.
                visual_distance = None

                if (
                    unmatched_track.appearance is None
                    and matched_track.appearance is None
                ):
                    pass
                elif (
                    unmatched_track.appearance is None
                    or matched_track.appearance is None
                ):
                    continue
                else:
                    visual_distance = appearance_distance(
                        unmatched_track.appearance,
                        matched_track.appearance
                    )

                    if visual_distance > 0.45:
                        continue

                overlap = self._box_overlap_over_smaller(
                    unmatched_track.bbox,
                    matched_track.bbox
                )

                if overlap < self.duplicate_iou_threshold:
                    continue

                smaller_scale = min(
                    self._box_scale(unmatched_track.bbox),
                    self._box_scale(matched_track.bbox)
                )

                if smaller_scale <= 0.0:
                    continue

                center_distance = self._box_center_distance(
                    unmatched_track.bbox,
                    matched_track.bbox
                )

                if center_distance > max(20.0, 0.75 * smaller_scale):
                    continue

                pair = (
                    unmatched_track.track_id,
                    matched_track.track_id
                )

                current_evidence.add(pair)

                self.duplicate_evidence[pair] = (
                    self.duplicate_evidence.get(pair, 0) + 1
                )

                evidence_count = self.duplicate_evidence[pair]

                # Always require consecutive evidence.
                if evidence_count < self.duplicate_confirm_frames:
                    break

                # Preserve the older ID.
                if unmatched_track.track_id < matched_track.track_id:

                    unmatched_track.bbox = list(matched_track.bbox)
                    unmatched_track.kalman = matched_track.kalman
                    unmatched_track.confidence = matched_track.confidence
                    unmatched_track.appearance = matched_track.appearance

                    unmatched_track.hits = max(
                        unmatched_track.hits,
                        matched_track.hits
                    )

                    unmatched_track.hit_streak = max(
                        unmatched_track.hit_streak,
                        matched_track.hit_streak
                    )

                    unmatched_track.age = max(
                        unmatched_track.age,
                        matched_track.age
                    )

                    unmatched_track.time_since_update = 0
                    unmatched_track.is_confirmed = True
                    unmatched_track.state = "confirmed"

                    retired_id = matched_track.track_id
                    kept_id = unmatched_track.track_id

                else:
                    retired_id = unmatched_track.track_id
                    kept_id = matched_track.track_id

                tracks_to_retire.add(retired_id)

                print(
                    f"[DUPLICATE TRACK] Retiring ID {retired_id}; "
                    f"keeping older ID {kept_id}; "
                    f"containment={overlap:.3f}; "
                    f"appearance_distance={'unavailable' if visual_distance is None else f'{visual_distance:.3f}'}; "
                    f"center_distance={center_distance:.1f}; "
                    f"evidence={evidence_count}"
                )

                break

        self.duplicate_evidence = {
            pair: count
            for pair, count in self.duplicate_evidence.items()
            if pair in current_evidence
        }

        return tracks_to_retire

    def update(self, detections, camera_transform=None):
        self.frame_count += 1
        self._detection_dedup_occurred = False

        # Deduplicate detections before assigning track IDs.
        detections = self._deduplicate_detections(detections)

        previous_missed = [
            track.time_since_update for track in self.tracks
        ]

        predicted_boxes = [
            track.predict(camera_transform)
            for track in self.tracks
        ]

        previous_track_ids = [
            track.track_id for track in self.tracks
        ]

        track_class_ids = [
            track.class_id for track in self.tracks
        ]

        track_appearances = [
            track.appearance for track in self.tracks
        ]

        track_filters = [
            track.kalman for track in self.tracks
        ]

        # STAGE 1: Normal association.
        first_diagnostics = {}

        matches, unmatched_tracks, unmatched_detections = (
            associate_detections(
                predicted_boxes,
                track_class_ids,
                detections,
                track_appearances=track_appearances,
                track_filters=track_filters,
                max_center_distance=self.max_center_distance,
                diagnostics=first_diagnostics,
                track_missed_frames=previous_missed
            )
        )

        self._accumulate_diagnostics(first_diagnostics)

        all_matches = list(matches)
        recovery_matches = []

        # STAGE 2: Recovery of previously lost confirmed tracks.
        recoverable_tracks = [
            index for index in unmatched_tracks
            if previous_missed[index] >= 1
            and previous_missed[index] < self.max_age
            and self.tracks[index].confirmed
        ]

        if recoverable_tracks and unmatched_detections:

            recovery_boxes = [
                predicted_boxes[index]
                for index in recoverable_tracks
            ]

            recovery_classes = [
                track_class_ids[index]
                for index in recoverable_tracks
            ]

            recovery_appearances = [
                track_appearances[index]
                for index in recoverable_tracks
            ]

            recovery_filters = [
                track_filters[index]
                for index in recoverable_tracks
            ]

            recovery_missed = [
                previous_missed[index]
                for index in recoverable_tracks
            ]

            remaining_detections = [
                detections[index]
                for index in unmatched_detections
            ]

            second_diagnostics = {}

            second_matches, _, _ = associate_detections(
                recovery_boxes,
                recovery_classes,
                remaining_detections,
                track_appearances=recovery_appearances,
                track_filters=recovery_filters,
                max_center_distance=self.max_center_distance,
                max_mahalanobis=18.0,
                max_cost=0.90,
                diagnostics=second_diagnostics,
                track_missed_frames=recovery_missed
            )

            self._accumulate_diagnostics(second_diagnostics)

            recovered_track_indices = set()
            recovered_detection_indices = set()

            for local_track_index, local_detection_index in second_matches:

                original_track_index = recoverable_tracks[
                    local_track_index
                ]

                original_detection_index = unmatched_detections[
                    local_detection_index
                ]

                recovery_matches.append(
                    (original_track_index, original_detection_index)
                )

                recovered_track_indices.add(original_track_index)
                recovered_detection_indices.add(original_detection_index)

            unmatched_detections = [
                index for index in unmatched_detections
                if index not in recovered_detection_indices
            ]

            unmatched_tracks = [
                index for index in unmatched_tracks
                if index not in recovered_track_indices
            ]

        all_matches.extend(recovery_matches)

        # Apply matches exactly once.
        for track_index, detection_index in all_matches:
            self.tracks[track_index].update(
                detections[detection_index]
            )

        for track_index in unmatched_tracks:
            self.tracks[track_index].mark_missed()

        # STAGE 3: Duplicate-track management.
        matched_track_indices = {
            track_index for track_index, _ in all_matches
        }

        duplicate_track_ids = self._find_duplicate_tracks(
            matched_track_indices,
            unmatched_tracks
        )

        self.association_stats["matched_pairs"] += len(all_matches)
        self.association_stats["recovery_matches"] += len(
            recovery_matches
        )

        self.association_stats["unmatched_tracks"] += len(
            unmatched_tracks
        )

        self.association_stats["unmatched_detections"] += len(
            unmatched_detections
        )

        # Create new IDs only after both association stages fail.
        created_track_ids = []

        for detection_index in unmatched_detections:
            detection = detections[detection_index]

            new_track = Track(
                track_id=self.next_track_id,
                bbox=detection["bbox"],
                class_id=detection["class_id"],
                class_name=detection["class_name"],
                confidence=detection["confidence"],
                appearance=detection.get("appearance"),
                min_hits=self.min_hits,
                is_moving=bool(detection.get("is_moving", True))
            )

            self.tracks.append(new_track)
            created_track_ids.append(self.next_track_id)
            self.next_track_id += 1

        self.association_stats["new_tracks"] += len(
            created_track_ids
        )

        if 180 <= self.frame_count <= 280:
            self._log_association_diagnostics(
                previous_track_ids,
                all_matches,
                recovery_matches,
                unmatched_tracks,
                unmatched_detections,
                created_track_ids
            )

        # Retire duplicate IDs and expired tracks.
        if duplicate_track_ids:

            self.association_stats["duplicate_tracks_retired"] += len(
                duplicate_track_ids
            )

            self.tracks = [
                track for track in self.tracks
                if track.track_id not in duplicate_track_ids
            ]

            self.duplicate_evidence = {
                pair: count
                for pair, count in self.duplicate_evidence.items()
                if pair[0] not in duplicate_track_ids
                and pair[1] not in duplicate_track_ids
            }

        self.tracks = [
            track for track in self.tracks
            if track.time_since_update <= self.max_age
        ]

        active_ids = {
            track.track_id for track in self.tracks
        }

        self.duplicate_evidence = {
            pair: count
            for pair, count in self.duplicate_evidence.items()
            if pair[0] in active_ids and pair[1] in active_ids
        }

        return [
            track.to_dict()
            for track in self.tracks
            if track.confirmed and track.time_since_update == 0
            and track.is_moving
        ]

    def _log_association_diagnostics(
        self,
        previous_track_ids,
        matches,
        recovery_matches,
        unmatched_tracks,
        unmatched_detections,
        created_track_ids
    ):
        if not unmatched_detections and not unmatched_tracks:
            return

        recovery_set = set(recovery_matches)

        print(
            f"\n[TRACKING DEBUG] Frame {self.frame_count} "
            f"({self.frame_count / 10.0:.1f}s)"
        )

        for track_index, detection_index in matches:
            track_id = previous_track_ids[track_index]

            if (track_index, detection_index) in recovery_set:
                print(
                    f"  RECOVERED: Track ID {track_id} "
                    f"<-> Detection {detection_index}"
                )
            else:
                print(
                    f"  MATCH: Track ID {track_id} "
                    f"<-> Detection {detection_index}"
                )

        for track_index in unmatched_tracks:
            print(
                f"  UNMATCHED TRACK: "
                f"ID {previous_track_ids[track_index]}"
            )

        for detection_index in unmatched_detections:
            print(
                f"  UNMATCHED DETECTION: {detection_index}"
            )

        if created_track_ids:
            print(f"  NEW TRACK IDS: {created_track_ids}")

    def print_association_summary(self):
        print("\nTRACK ASSOCIATION SUMMARY")
        print("--------------------------------")

        for key, value in self.association_stats.items():
            print(f"{key}: {value}")

    def reset(self):
        self.tracks.clear()
        self.next_track_id = 1
        self.frame_count = 0
        self.duplicate_evidence.clear()

        for key in self.association_stats:
            self.association_stats[key] = 0

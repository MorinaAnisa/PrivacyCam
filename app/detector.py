from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np

BoundingBox = Tuple[int, int, int, int]


@dataclass
class DetectionConfig:
    scale_factor: float = 1.1
    min_neighbors: int = 6
    min_size: Tuple[int, int] = (45, 45)
    use_profile: bool = True
    use_rotations: bool = True
    merge_iou_threshold: float = 0.5


class FaceDetector:
    def __init__(self, config: DetectionConfig | None = None) -> None:
        self.config = config or DetectionConfig()

        frontal_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        profile_path = cv2.data.haarcascades + "haarcascade_profileface.xml"

        self.frontal_classifier = cv2.CascadeClassifier(frontal_path)
        if self.frontal_classifier.empty():
            raise RuntimeError("Failed to load frontal Haar cascade face detector.")

        self.profile_classifier = cv2.CascadeClassifier(profile_path)
        if self.profile_classifier.empty():
            raise RuntimeError("Failed to load profile Haar cascade face detector.")

    def detect(self, frame: np.ndarray) -> List[BoundingBox]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        frame_height, frame_width = gray.shape[:2]

        detections: List[BoundingBox] = []
        detections.extend(self._detect_frontal(gray))

        if self.config.use_profile:
            detections.extend(self._detect_profile(gray))
            detections.extend(self._detect_profile_flipped(gray, frame_width))

        if self.config.use_rotations:
            detections.extend(
                self._detect_rotated(
                    gray,
                    clockwise=True,
                    frame_width=frame_width,
                    frame_height=frame_height,
                )
            )
            detections.extend(
                self._detect_rotated(
                    gray,
                    clockwise=False,
                    frame_width=frame_width,
                    frame_height=frame_height,
                )
            )

        merged = self._merge_overlapping_boxes(detections, self.config.merge_iou_threshold)
        return self._filter_nested_boxes(merged)

    def _detect_frontal(self, gray: np.ndarray) -> List[BoundingBox]:
        faces = self.frontal_classifier.detectMultiScale(
            gray,
            scaleFactor=self.config.scale_factor,
            minNeighbors=self.config.min_neighbors,
            minSize=self.config.min_size,
        )
        return [(int(x), int(y), int(w), int(h)) for x, y, w, h in faces]

    def _detect_profile(self, gray: np.ndarray) -> List[BoundingBox]:
        faces = self.profile_classifier.detectMultiScale(
            gray,
            scaleFactor=self.config.scale_factor,
            minNeighbors=self.config.min_neighbors,
            minSize=self.config.min_size,
        )
        return [(int(x), int(y), int(w), int(h)) for x, y, w, h in faces]

    def _detect_profile_flipped(self, gray: np.ndarray, original_width: int) -> List[BoundingBox]:
        flipped = cv2.flip(gray, 1)
        flipped_faces = self.profile_classifier.detectMultiScale(
            flipped,
            scaleFactor=self.config.scale_factor,
            minNeighbors=self.config.min_neighbors,
            minSize=self.config.min_size,
        )

        remapped: List[BoundingBox] = []
        for x, y, w, h in flipped_faces:
            original_x = original_width - (x + w)
            remapped.append((int(original_x), int(y), int(w), int(h)))
        return remapped

    def _detect_rotated(
        self,
        gray: np.ndarray,
        clockwise: bool,
        frame_width: int,
        frame_height: int,
    ) -> List[BoundingBox]:
        rotated = cv2.rotate(
            gray,
            cv2.ROTATE_90_CLOCKWISE if clockwise else cv2.ROTATE_90_COUNTERCLOCKWISE,
        )

        rotated_faces = self.frontal_classifier.detectMultiScale(
            rotated,
            scaleFactor=self.config.scale_factor,
            minNeighbors=self.config.min_neighbors,
            minSize=self.config.min_size,
        )

        remapped: List[BoundingBox] = []
        for x_r, y_r, w_r, h_r in rotated_faces:
            if clockwise:
                x = int(y_r)
                y = int(frame_height - (x_r + w_r))
                w = int(h_r)
                h = int(w_r)
            else:
                x = int(frame_width - (y_r + h_r))
                y = int(x_r)
                w = int(h_r)
                h = int(w_r)

            remapped.append(self._clamp_box((x, y, w, h), frame_width, frame_height))

        return remapped

    @staticmethod
    def _clamp_box(box: BoundingBox, frame_width: int, frame_height: int) -> BoundingBox:
        x, y, w, h = box
        x = max(0, min(x, frame_width - 1))
        y = max(0, min(y, frame_height - 1))
        w = max(1, min(w, frame_width - x))
        h = max(1, min(h, frame_height - y))
        return x, y, w, h

    def _merge_overlapping_boxes(
        self,
        boxes: List[BoundingBox],
        iou_threshold: float,
    ) -> List[BoundingBox]:
        if not boxes:
            return []

        boxes = sorted(boxes, key=lambda b: b[2] * b[3], reverse=True)
        merged: List[BoundingBox] = []

        for box in boxes:
            matched_index = -1
            for i, existing in enumerate(merged):
                if self._iou(box, existing) >= iou_threshold:
                    matched_index = i
                    break

            if matched_index == -1:
                merged.append(box)
            else:
                merged[matched_index] = self._union_box(merged[matched_index], box)

        return merged

    def _filter_nested_boxes(self, boxes: List[BoundingBox]) -> List[BoundingBox]:
        filtered: List[BoundingBox] = []

        for i, box_a in enumerate(boxes):
            ax, ay, aw, ah = box_a
            area_a = aw * ah
            keep = True

            for j, box_b in enumerate(boxes):
                if i == j:
                    continue

                bx, by, bw, bh = box_b
                area_b = bw * bh

                inside = (
                    ax >= bx and
                    ay >= by and
                    ax + aw <= bx + bw and
                    ay + ah <= by + bh
                )

                if inside and area_b >= area_a * 1.2:
                    keep = False
                    break

            if keep:
                filtered.append(box_a)

        return filtered

    @staticmethod
    def _iou(a: BoundingBox, b: BoundingBox) -> float:
        ax, ay, aw, ah = a
        bx, by, bw, bh = b

        ax2, ay2 = ax + aw, ay + ah
        bx2, by2 = bx + bw, by + bh

        inter_x1 = max(ax, bx)
        inter_y1 = max(ay, by)
        inter_x2 = min(ax2, bx2)
        inter_y2 = min(ay2, by2)

        inter_w = max(0, inter_x2 - inter_x1)
        inter_h = max(0, inter_y2 - inter_y1)
        inter_area = inter_w * inter_h

        area_a = aw * ah
        area_b = bw * bh
        union_area = area_a + area_b - inter_area

        if union_area <= 0:
            return 0.0

        return inter_area / union_area

    @staticmethod
    def _union_box(a: BoundingBox, b: BoundingBox) -> BoundingBox:
        ax, ay, aw, ah = a
        bx, by, bw, bh = b

        x1 = min(ax, bx)
        y1 = min(ay, by)
        x2 = max(ax + aw, bx + bw)
        y2 = max(ay + ah, by + bh)

        return x1, y1, x2 - x1, y2 - y1



# file: app/tracker.py
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple

BoundingBox = Tuple[int, int, int, int]


@dataclass
class TemporalBoxMemory:
    max_missing_frames: int = 8
    _boxes: List[BoundingBox] = field(default_factory=list)
    _missing_frames: int = 0

    def update(self, detections: List[BoundingBox]) -> List[BoundingBox]:
        if detections:
            self._boxes = detections
            self._missing_frames = 0
            return self._boxes

        if self._boxes and self._missing_frames < self.max_missing_frames:
            self._missing_frames += 1
            return self._boxes

        self._boxes = []
        self._missing_frames = 0
        return self._boxes

    @property
    def missing_frames(self) -> int:
        return self._missing_frames
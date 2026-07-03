from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Tuple

import cv2
import numpy as np

BoundingBox = Tuple[int, int, int, int]


@dataclass
class ProtectionConfig:
    mode: str = "blur"
    blur_kernel: int = 121
    pixelation_blocks: int = 12
    expand_ratio: float = 0.30
    blackout_color: Tuple[int, int, int] = (0, 0, 0)


class IdentityProtector:
    def __init__(self, config: ProtectionConfig | None = None) -> None:
        self.config = config or ProtectionConfig()

    def set_mode(self, mode: str) -> None:
        if mode not in {"blur", "pixelate", "blackout"}:
            raise ValueError(f"Unsupported protection mode: {mode}")
        self.config.mode = mode

    def increase_blur(self, step: int = 10) -> None:
        self.config.blur_kernel = self._make_odd(self.config.blur_kernel + step)

    def decrease_blur(self, step: int = 10) -> None:
        self.config.blur_kernel = self._make_odd(max(3, self.config.blur_kernel - step))

    def protect(self, frame: np.ndarray, boxes: Iterable[BoundingBox]) -> np.ndarray:
        output = frame.copy()
        frame_height, frame_width = output.shape[:2]

        for box in boxes:
            x, y, w, h = self._expand_box(box, frame_width, frame_height)
            roi = output[y:y + h, x:x + w]
            if roi.size == 0:
                continue

            if self.config.mode == "blur":
                protected_roi = self._blur(roi)
            elif self.config.mode == "pixelate":
                protected_roi = self._pixelate(roi)
            elif self.config.mode == "blackout":
                protected_roi = self._blackout(roi)
            else:
                raise ValueError(f"Unsupported protection mode: {self.config.mode}")

            output[y:y + h, x:x + w] = protected_roi

        return output

    def _expand_box(
        self,
        box: BoundingBox,
        frame_width: int,
        frame_height: int,
    ) -> BoundingBox:
        x, y, w, h = box
        dx = int(w * self.config.expand_ratio)
        dy = int(h * self.config.expand_ratio)

        x1 = max(0, x - dx)
        y1 = max(0, y - dy)
        x2 = min(frame_width, x + w + dx)
        y2 = min(frame_height, y + h + dy)

        return x1, y1, x2 - x1, y2 - y1

    def _blur(self, roi: np.ndarray) -> np.ndarray:
        kernel = self._make_odd(max(3, self.config.blur_kernel))
        return cv2.GaussianBlur(roi, (kernel, kernel), 0)

    def _pixelate(self, roi: np.ndarray) -> np.ndarray:
        height, width = roi.shape[:2]
        downscaled_width = max(1, width // max(2, self.config.pixelation_blocks))
        downscaled_height = max(1, height // max(2, self.config.pixelation_blocks))
        temp = cv2.resize(roi, (downscaled_width, downscaled_height), interpolation=cv2.INTER_LINEAR)
        return cv2.resize(temp, (width, height), interpolation=cv2.INTER_NEAREST)

    def _blackout(self, roi: np.ndarray) -> np.ndarray:
        result = roi.copy()
        result[:, :] = self.config.blackout_color
        return result

    @staticmethod
    def _make_odd(value: int) -> int:
        return value if value % 2 == 1 else value + 1
from __future__ import annotations

import numpy as np


class VirtualCameraOutput:
    def __init__(self) -> None:
        self._camera = None

    @property
    def is_active(self) -> bool:
        return self._camera is not None

    def start(self, width: int, height: int, fps: float) -> str:
        import pyvirtualcam

        self.close()
        safe_fps = fps if fps > 0 else 20.0
        self._camera = pyvirtualcam.Camera(
            width=width,
            height=height,
            fps=safe_fps,
            fmt=pyvirtualcam.PixelFormat.BGR,
        )
        return self._camera.device

    def send_bgr_frame(self, frame) -> None:
        if self._camera is None:
            return

        bgr_frame = np.ascontiguousarray(frame)
        self._camera.send(bgr_frame)
        self._camera.sleep_until_next_frame()

    def close(self) -> None:
        if self._camera is not None:
            self._camera.close()
            self._camera = None

# file: app/webcam.py
from __future__ import annotations

import time
from pathlib import Path

import cv2

from app.detector import BoundingBox
from app.detector import FaceDetector
from app.protector import IdentityProtector
from app.tracker import TemporalBoxMemory
from app.utils import ensure_parent_dir


def open_webcam(camera_index: int = 0):
    backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]

    for backend in backends:
        camera = cv2.VideoCapture(camera_index, backend)
        if not camera.isOpened():
            camera.release()
            continue

        ok, frame = camera.read()
        if ok and frame is not None and frame.size > 0:
            return camera

        camera.release()

    camera = cv2.VideoCapture(camera_index)
    if not camera.isOpened():
        return camera

    ok, frame = camera.read()
    if ok and frame is not None and frame.size > 0:
        return camera

    camera.release()
    return cv2.VideoCapture()


def process_webcam_frame(
    frame,
    detector: FaceDetector,
    protector: IdentityProtector,
    memory: TemporalBoxMemory,
) -> tuple[object, list[BoundingBox], list[BoundingBox]]:
    detections = detector.detect(frame)
    active_boxes = memory.update(detections)
    protected = protector.protect(frame, active_boxes)
    return protected, detections, active_boxes


def _draw_hud(
    frame,
    mode: str,
    faces_count: int,
    fps: float,
    blur_kernel: int,
    persistence_frames: int,
    missed_frames: int,
) -> None:
    lines = [
        "PrivacyCam",
        f"Mode: {mode}",
        f"Faces: {faces_count}",
        f"FPS: {fps:.1f}",
        f"Blur kernel: {blur_kernel}",
        f"Persistence: {missed_frames}/{persistence_frames}",
        "Q quit | B blur | P pixelate | K blackout | + stronger | - weaker",
    ]

    y = 30
    for i, line in enumerate(lines):
        cv2.putText(
            frame,
            line,
            (10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75 if i == 0 else 0.6,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
        y += 30


def run_webcam(
    detector: FaceDetector,
    protector: IdentityProtector,
    camera_index: int = 0,
    output_path: Path | None = None,
    persistence_frames: int = 8,
) -> int:
    camera = open_webcam(camera_index)
    if not camera.isOpened():
        raise ValueError(f"Could not open webcam at index {camera_index}")

    for _ in range(5):
        ok, _frame = camera.read()
        if not ok:
            break

    fps = camera.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 20.0

    frame_width = int(camera.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    frame_height = int(camera.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480

    writer = None
    if output_path is not None:
        ensure_parent_dir(output_path)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(output_path), fourcc, fps, (frame_width, frame_height))
        if not writer.isOpened():
            camera.release()
            raise IOError(f"Failed to create webcam recording: {output_path}")

    memory = TemporalBoxMemory(max_missing_frames=persistence_frames)

    frames_processed = 0
    faces_detected_total = 0
    fps_value = 0.0
    last_fps_time = time.time()
    frames_since_fps_update = 0

    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                raise RuntimeError("Failed to read frame from webcam.")

            protected, detections, active_boxes = process_webcam_frame(
                frame,
                detector,
                protector,
                memory,
            )

            frames_processed += 1
            frames_since_fps_update += 1
            faces_detected_total += len(detections)

            now = time.time()
            elapsed = now - last_fps_time
            if elapsed >= 0.5:
                fps_value = frames_since_fps_update / elapsed
                frames_since_fps_update = 0
                last_fps_time = now

            _draw_hud(
                protected,
                mode=protector.config.mode,
                faces_count=len(active_boxes),
                fps=fps_value,
                blur_kernel=protector.config.blur_kernel,
                persistence_frames=persistence_frames,
                missed_frames=memory.missing_frames,
            )

            if writer is not None:
                writer.write(protected)

            cv2.imshow("PrivacyCam - Live Protection", protected)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("b"):
                protector.set_mode("blur")
            elif key == ord("p"):
                protector.set_mode("pixelate")
            elif key == ord("k"):
                protector.set_mode("blackout")
            elif key in (ord("+"), ord("=")):
                protector.increase_blur()
            elif key in (ord("-"), ord("_")):
                protector.decrease_blur()
    finally:
        camera.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()

    print(f"Frames processed: {frames_processed}")
    print(f"Faces detected: {faces_detected_total}")
    return 0
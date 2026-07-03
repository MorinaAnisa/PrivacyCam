from __future__ import annotations

from pathlib import Path

import cv2

from app.detector import FaceDetector
from app.protector import IdentityProtector
from app.utils import ensure_parent_dir


def process_video(
    input_path: Path,
    output_path: Path,
    detector: FaceDetector,
    protector: IdentityProtector,
    display: bool = False,
) -> None:
    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        raise ValueError(f"Could not open video: {input_path}")

    fps = capture.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 25.0

    frame_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

    ensure_parent_dir(output_path)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (frame_width, frame_height))
    if not writer.isOpened():
        capture.release()
        raise IOError(f"Failed to create output video: {output_path}")

    frames_processed = 0
    faces_detected_total = 0

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break

            boxes = detector.detect(frame)
            protected = protector.protect(frame, boxes)

            writer.write(protected)
            frames_processed += 1
            faces_detected_total += len(boxes)

            if display:
                cv2.imshow("PrivacyCam - Video Preview", protected)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        capture.release()
        writer.release()
        if display:
            cv2.destroyAllWindows()

    print(f"Saved video to: {output_path}")
    print(f"Frames processed: {frames_processed}")
    print(f"Faces detected: {faces_detected_total}")
from __future__ import annotations

from pathlib import Path

import cv2

from app.detector import FaceDetector
from app.protector import IdentityProtector
from app.utils import ensure_parent_dir


def process_image(input_path: Path, output_path: Path, detector: FaceDetector, protector: IdentityProtector) -> None:
    frame = cv2.imread(str(input_path))
    if frame is None:
        raise ValueError(f"Could not read image: {input_path}")

    boxes = detector.detect(frame)
    protected = protector.protect(frame, boxes)

    ensure_parent_dir(output_path)
    ok = cv2.imwrite(str(output_path), protected)
    if not ok:
        raise IOError(f"Failed to save processed image: {output_path}")

    print(f"Saved image to: {output_path}")
    print(f"Faces detected: {len(boxes)}")
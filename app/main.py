# file: app/main.py
from __future__ import annotations

import argparse
from pathlib import Path

from app.detector import DetectionConfig, FaceDetector
from app.image_mode import process_image
from app.protector import IdentityProtector, ProtectionConfig
from app.utils import build_output_path, infer_media_type
from app.video_mode import process_video
from app.webcam import run_webcam


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PrivacyCam - Real-Time Identity Protection")
    parser.add_argument("--input", type=str, help="Path to an image or video file. Leave empty for webcam mode.")
    parser.add_argument("--output", type=str, help="Path to save processed output.")
    parser.add_argument("--mode", type=str, default="blur", choices=["blur", "pixelate", "blackout"])
    parser.add_argument("--blur-kernel", type=int, default=121)
    parser.add_argument("--pixelation-blocks", type=int, default=12)
    parser.add_argument("--expand-ratio", type=float, default=0.30)
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--display", action="store_true")
    parser.add_argument("--scale-factor", type=float, default=1.1)
    parser.add_argument("--min-neighbors", type=int, default=6)
    parser.add_argument("--persistence-frames", type=int, default=8)
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    detector = FaceDetector(
        DetectionConfig(
            scale_factor=args.scale_factor,
            min_neighbors=args.min_neighbors,
        )
    )
    protector = IdentityProtector(
        ProtectionConfig(
            mode=args.mode,
            blur_kernel=args.blur_kernel,
            pixelation_blocks=args.pixelation_blocks,
            expand_ratio=args.expand_ratio,
        )
    )

    if args.input:
        input_path = Path(args.input)
        if not input_path.exists():
            raise FileNotFoundError(f"Input file does not exist: {input_path}")

        output_path = Path(args.output) if args.output else build_output_path(input_path)
        media_type = infer_media_type(input_path)

        if media_type == "image":
            process_image(input_path, output_path, detector, protector)
        else:
            process_video(input_path, output_path, detector, protector, display=args.display)
        return 0

    output_path = Path(args.output) if args.output else None
    return run_webcam(
        detector=detector,
        protector=protector,
        camera_index=args.camera_index,
        output_path=output_path,
        persistence_frames=args.persistence_frames,
    )


if __name__ == "__main__":
    raise SystemExit(main())
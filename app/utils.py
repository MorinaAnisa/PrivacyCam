from __future__ import annotations

from datetime import datetime
from pathlib import Path


def infer_media_type(path: Path) -> str:
    suffix = path.suffix.lower()
    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    video_extensions = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

    if suffix in image_extensions:
        return "image"
    if suffix in video_extensions:
        return "video"
    raise ValueError(f"Unsupported file type: {suffix}")


def ensure_parent_dir(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def build_output_path(input_path: Path, output_dir: str = "output") -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    return output_root / f"{input_path.stem}_protected_{timestamp}{input_path.suffix}"
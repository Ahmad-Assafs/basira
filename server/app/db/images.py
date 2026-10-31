"""Frame images as JPEG files on disk; the database keeps only their paths."""

import time
from pathlib import Path

import cv2
import numpy as np


class ImageFiles:
    def __init__(self, root: Path, jpeg_quality: int = 90) -> None:
        self.root = root
        self.jpeg_quality = jpeg_quality

    def save(self, frame_id: int, timestamp: float, image: np.ndarray) -> str:
        """Writes the frame under a folder per day and returns its path relative to the root."""
        relative = f"{time.strftime('%Y-%m-%d', time.localtime(timestamp))}/{frame_id:08d}.jpg"
        ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
        if not ok:
            raise ValueError(f"could not encode frame {frame_id}")
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(jpeg.tobytes())
        return relative

    def load(self, relative: str) -> np.ndarray | None:
        path = self.root / relative
        if not path.is_file():
            return None
        return cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)

    def delete(self, relative: str) -> None:
        path = self.root / relative
        path.unlink(missing_ok=True)
        try:
            path.parent.rmdir()  # Only succeeds once the day folder is empty
        except OSError:
            pass

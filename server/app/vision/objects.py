"""Finds objects in frames (people, chairs, cars, ...) with a YOLO model."""

import logging
from pathlib import Path

import numpy as np

from app.vision.results import Box, DetectedObject

log = logging.getLogger(__name__)


def horizontal_position(box: Box, width: int) -> str:
    center = (box[0] + box[2]) / 2
    if center < width / 3:
        return "left"
    if center > 2 * width / 3:
        return "right"
    return "center"


class ObjectDetector:
    """Loads the YOLO model on first use; the weights download automatically the first time."""

    def __init__(self, model_path: Path, device: str = "cpu", min_confidence: float = 0.35) -> None:
        self.model_path = model_path
        self.device = device
        self.min_confidence = min_confidence
        self._model = None

    def load(self) -> None:
        if self._model is not None:
            return
        from ultralytics import YOLO  # Heavy import (PyTorch), only when detection is actually used

        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        self._model = YOLO(str(self.model_path))
        # The first inference is slow (CUDA setup); do it now rather than on the first real frame
        self._model.predict(np.zeros((640, 640, 3), dtype=np.uint8), device=self.device, verbose=False)
        log.info("Object detector ready: %s on %s", self.model_path.name, self.device)

    def detect(self, image: np.ndarray) -> list[DetectedObject]:
        self.load()
        height, width = image.shape[:2]
        result = self._model.predict(image, conf=self.min_confidence, device=self.device, verbose=False)[0]
        objects = []
        for xyxy, cls, conf in zip(result.boxes.xyxy.tolist(), result.boxes.cls.tolist(), result.boxes.conf.tolist()):
            box = tuple(int(v) for v in xyxy)
            area = (box[2] - box[0]) * (box[3] - box[1]) / (width * height)
            objects.append(
                DetectedObject(
                    label=result.names[int(cls)],
                    confidence=round(float(conf), 3),
                    box=box,
                    position=horizontal_position(box, width),
                    area=round(area, 4),
                )
            )
        return objects

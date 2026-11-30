"""Privacy: every face, and the text of any bank card or ID, is pixelated before a frame is stored, so
the database, the dashboard and the answer model never get an identifiable face or a card number.
Basira only detects that a face is there (OpenCV's YuNet); it never recognizes whose it is.
"""

import logging
import re
import threading
import urllib.request
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

log = logging.getLogger(__name__)

MODEL_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
MIN_SCORE = 0.6
MARGIN = 0.25  # Grow each box by this much per side: hair and ears identify people too
BLOCKS = 8  # A face becomes at most 8x8 coloured squares


def pixelate(image: np.ndarray, boxes: list[tuple[int, int, int, int]]) -> np.ndarray:
    """Pixelates each (x, y, w, h) box, grown by MARGIN and clipped to the image. Returns a copy."""
    out = image.copy()
    height, width = image.shape[:2]
    for x, y, w, h in boxes:
        x1, y1 = max(0, int(x - w * MARGIN)), max(0, int(y - h * MARGIN))
        x2, y2 = min(width, int(x + w * (1 + MARGIN))), min(height, int(y + h * (1 + MARGIN)))
        if x2 <= x1 or y2 <= y1:
            continue
        face = out[y1:y2, x1:x2]
        small = cv2.resize(face, (min(BLOCKS, x2 - x1), min(BLOCKS, y2 - y1)), interpolation=cv2.INTER_AREA)
        out[y1:y2, x1:x2] = cv2.resize(small, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)
    return out


class FaceBlurrer:
    """Downloads the YuNet model (230 KB) on first use. Called from the frame processor's one thread."""

    def __init__(self, model_path: Path, min_score: float = MIN_SCORE) -> None:
        self.model_path = model_path
        self.min_score = min_score
        self._detector = None
        self._lock = threading.Lock()

    def _load(self):
        with self._lock:
            if self._detector is None:
                if not self.model_path.exists():
                    self.model_path.parent.mkdir(parents=True, exist_ok=True)
                    log.info("Downloading the face detector to %s", self.model_path)
                    urllib.request.urlretrieve(MODEL_URL, self.model_path)
                self._detector = cv2.FaceDetectorYN.create(str(self.model_path), "", (320, 320), self.min_score)
            return self._detector

    def faces(self, image: np.ndarray) -> list[tuple[int, int, int, int]]:
        detector = self._load()
        height, width = image.shape[:2]
        detector.setInputSize((width, height))
        _, found = detector.detect(image)
        return [] if found is None else [tuple(int(v) for v in row[:4]) for row in found]

    def __call__(self, image: np.ndarray) -> tuple[np.ndarray, int]:
        """The image with every face pixelated, and how many faces there were."""
        boxes = self.faces(image)
        return (pixelate(image, boxes), len(boxes)) if boxes else (image, 0)


# Words printed on bank cards and identity documents, in English, French and Arabic (OCR text is upper-cased first)
DOCUMENT_WORDS = re.compile(
    r"VISA|MASTERCARD|AMERICAN EXPRESS|DEBIT|CREDIT|VALID THRU|EXPIRES|CARDHOLDER|IDENTITY|IDENTIT[EÉ]|"
    r"IDENTIFICATION|PASSPORT|PASSEPORT|DRIVING LICEN|PERMIS DE CONDUIRE|DATE OF BIRTH|NAISSANCE|NATIONALIT|"
    r"هوية|بطاقة|جواز|تاريخ الولادة|تاريخ الميلاد|الجنسية|رقم السجل"
)
MIN_NUMBER_DIGITS = 9  # Card numbers (16), ID and passport numbers; shorter ones are prices, times, rooms


class TextItemLike(Protocol):
    text: str
    box: tuple[int, int, int, int]  # x1, y1, x2, y2


class TextReaderLike(Protocol):
    def read(self, image: np.ndarray) -> list: ...


def is_sensitive_document(items: list[TextItemLike]) -> bool:
    """A bank card or ID: card/ID words, a passport's machine-readable line, or a long number on one line
    (OCR often splits "4111 1111 1111 1111" into four boxes, so the digits of each line are added up)."""
    for item in items:
        if "<<" in item.text or DOCUMENT_WORDS.search(item.text.upper()):
            return True
        y1, y2 = item.box[1], item.box[3]
        middle, half_height = (y1 + y2) / 2, (y2 - y1) / 2
        line = [other for other in items if abs((other.box[1] + other.box[3]) / 2 - middle) <= half_height]
        if sum(ch.isdigit() for other in line for ch in other.text) >= MIN_NUMBER_DIGITS:
            return True
    return False


class SensitiveTextBlurrer:
    """Reads the text of a frame before it is stored; on a bank card or ID, every line of text is pixelated
    (names and dates too, not only the number). The ID photo is a face, which FaceBlurrer already hides."""

    def __init__(self, text_reader: TextReaderLike) -> None:
        self.text_reader = text_reader

    def __call__(self, image: np.ndarray) -> tuple[np.ndarray, int]:
        """The image with the document's text pixelated, and how many text lines were hidden."""
        items = self.text_reader.read(image)
        if not is_sensitive_document(items):
            return image, 0
        boxes = [(x1, y1, x2 - x1, y2 - y1) for x1, y1, x2, y2 in (item.box for item in items)]
        return pixelate(image, boxes), len(boxes)

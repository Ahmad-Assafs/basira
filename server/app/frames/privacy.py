"""Privacy: every face, and the text of any bank card or ID, is pixelated before a frame is stored, so
the database, the dashboard and the answer model never get an identifiable face or a card number.
Basira only detects that a face is there (OpenCV's YuNet); it never recognizes whose it is.
"""

import logging
import re
import threading
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

log = logging.getLogger(__name__)

MODEL_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
MIN_SCORE = 0.6
MARGIN = 0.25  # Grow each box by this much per side: hair and ears identify people too
BLOCKS = 8  # A face becomes at most 8x8 coloured squares


def pixelate(image: np.ndarray, boxes: list[tuple[int, int, int, int]], margin: float = MARGIN) -> np.ndarray:
    """Pixelates each (x, y, w, h) box, grown by `margin` per side and clipped to the image. Returns a copy."""
    out = image.copy()
    height, width = image.shape[:2]
    for x, y, w, h in boxes:
        x1, y1 = max(0, int(x - w * margin)), max(0, int(y - h * margin))
        x2, y2 = min(width, int(x + w * (1 + margin))), min(height, int(y + h * (1 + margin)))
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
    def remember(self, image: np.ndarray, items: list) -> None: ...


class EmbedderLike(Protocol):
    def embed_images(self, images: list[np.ndarray]) -> np.ndarray: ...
    def embed_text(self, text: str) -> np.ndarray: ...


# CLIP compares each tile of the frame with these; a tile is a card when the card prompts win
CARD_PROMPTS = ("a credit card", "a bank card held in a hand", "an ID card", "a passport", "a driving licence")
OTHER_PROMPTS = (
    "a phone", "a room", "a person", "a face", "a wall", "a bed", "a pillow", "a keyboard", "a computer screen",
    "a book", "furniture", "a door", "a hand", "a shirt", "a table", "a window", "a bottle", "a box", "a sign",
    "a ceiling", "a floor", "clothes", "a blanket",
)
MIN_CARD_SCORE = 0.5  # Measured: a held bank card 0.99998; 143 ordinary frames all below 0.3 except one blurry keyboard (0.74)


class CardFinder:
    """Finds bank cards and IDs that OCR can't read (small, tilted, blurry, embossed digits) by how they look:
    CLIP compares overlapping tiles of the frame with "a photo of a credit card" and with everyday things."""

    def __init__(self, embedder: Callable[[], EmbedderLike | None]) -> None:
        self.embedder = embedder  # None while CLIP is still loading
        self._prompts: np.ndarray | None = None

    def __call__(self, image: np.ndarray) -> list[tuple[int, int, int, int]]:
        """(x, y, w, h) of every tile that shows a card."""
        embedder = self.embedder()
        if embedder is None:  # shortcut: for the few seconds CLIP takes to load, cards are only found by their text
            return []
        if self._prompts is None:
            self._prompts = np.stack([embedder.embed_text(f"a photo of {p}") for p in CARD_PROMPTS + OTHER_PROMPTS])
        boxes = tiles(*image.shape[:2])
        logits = 100 * embedder.embed_images([image[y : y + h, x : x + w] for x, y, w, h in boxes]) @ self._prompts.T
        chances = np.exp(logits - logits.max(axis=1, keepdims=True))
        card_share = chances[:, : len(CARD_PROMPTS)].sum(axis=1) / chances.sum(axis=1)
        return [box for box, share in zip(boxes, card_share) if share >= MIN_CARD_SCORE]


def tiles(height: int, width: int) -> list[tuple[int, int, int, int]]:
    """Half-width, third-height tiles overlapping by half: a card held up fills most of one."""
    tile_w, tile_h = width // 2, height // 3
    return [
        (x, y, tile_w, tile_h)
        for y in range(0, height - tile_h + 1, tile_h // 2)
        for x in range(0, width - tile_w + 1, tile_w // 2)
    ]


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
    """Before a frame is stored: a bank card or ID read by OCR gets every line of its text pixelated (names and
    dates too, not only the number); one OCR can't read is found by its look (CardFinder) and pixelated whole.
    The ID photo is a face, which FaceBlurrer already hides."""

    def __init__(
        self,
        text_reader: TextReaderLike,
        find_cards: Callable[[np.ndarray], list] | None = None,
        on_found: Callable[[], object] | None = None,
    ) -> None:
        self.text_reader = text_reader
        self.find_cards = find_cards
        self.on_found = on_found  # Tells the user a card or ID was seen (and hidden)

    def __call__(self, image: np.ndarray) -> tuple[np.ndarray, int]:
        """The image with cards and IDs pixelated, and how many areas were hidden."""
        items = self.text_reader.read(image)
        document = is_sensitive_document(items)
        text = [(x1, y1, x2 - x1, y2 - y1) for x1, y1, x2, y2 in (item.box for item in items)] if document else []
        cards = self.find_cards(image) if self.find_cards else []
        if text:
            image = pixelate(image, text)
        if cards:
            image = pixelate(image, cards, margin=0)
        # The analyzer reads this same image next: hand it the text already read, minus what was just hidden
        kept = [] if document else [item for item in items if not any(overlaps(item.box, card) for card in cards)]
        self.text_reader.remember(image, kept)
        if (text or cards) and self.on_found:
            self.on_found()
        return image, len(text) + len(cards)


def overlaps(box: tuple[int, int, int, int], tile: tuple[int, int, int, int]) -> bool:
    """box is x1, y1, x2, y2; tile is x, y, w, h."""
    x, y, w, h = tile
    return box[0] < x + w and box[2] > x and box[1] < y + h and box[3] > y

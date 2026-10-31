"""Runs OCR and object detection on kept frames in a background thread.

Models are slow compared with frame selection, so they get their own worker.
If it falls behind, the oldest waiting frames are dropped: answers should be
about what is in front of the user now, not a backlog.
"""

import logging
import queue
import threading
import time
from typing import Protocol

import numpy as np

from app.vision.results import DetectedObject, FrameAnalysis, TextItem

log = logging.getLogger(__name__)


class TextReaderLike(Protocol):
    def load(self) -> None: ...
    def read(self, image: np.ndarray) -> list[TextItem]: ...


class ObjectDetectorLike(Protocol):
    def load(self) -> None: ...
    def detect(self, image: np.ndarray) -> list[DetectedObject]: ...


class FrameLike(Protocol):
    id: int
    image: np.ndarray


class AnalysisStore(Protocol):
    def set_analysis(self, frame_id: int, analysis: FrameAnalysis) -> None: ...


def analyze(image: np.ndarray, text_reader: TextReaderLike, detector: ObjectDetectorLike) -> FrameAnalysis:
    started = time.perf_counter()
    texts = text_reader.read(image)
    ocr_done = time.perf_counter()
    objects = detector.detect(image)
    detect_done = time.perf_counter()
    return FrameAnalysis(
        texts=tuple(texts),
        objects=tuple(objects),
        ocr_ms=round((ocr_done - started) * 1000, 1),
        detect_ms=round((detect_done - ocr_done) * 1000, 1),
    )


class FrameAnalyzer:
    def __init__(
        self,
        store: AnalysisStore,
        text_reader: TextReaderLike,
        detector: ObjectDetectorLike,
        device: str = "cpu",
        queue_size: int = 4,
    ) -> None:
        self._store = store
        self._text_reader = text_reader
        self._detector = detector
        self.device = device
        self._queue: queue.Queue[FrameLike] = queue.Queue(maxsize=queue_size)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._ready = False
        self._error: str | None = None
        self._load_seconds: float | None = None
        self._analyzed = 0
        self._dropped = 0
        self._total_ocr_ms = 0.0
        self._total_detect_ms = 0.0

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="frame-analyzer", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)

    def submit(self, frame: FrameLike) -> None:
        """Queues a kept frame for analysis, dropping the oldest waiting one if the queue is full."""
        while True:
            try:
                self._queue.put_nowait(frame)
                return
            except queue.Full:
                try:
                    self._queue.get_nowait()
                    with self._lock:
                        self._dropped += 1
                except queue.Empty:
                    pass

    def stats(self) -> dict:
        with self._lock:
            n = self._analyzed
            return {
                "ready": self._ready,
                "error": self._error,
                "device": self.device,
                "model_load_seconds": self._load_seconds,
                "analyzed": n,
                "dropped": self._dropped,
                "queued": self._queue.qsize(),
                "avg_ocr_ms": round(self._total_ocr_ms / n, 1) if n else None,
                "avg_detect_ms": round(self._total_detect_ms / n, 1) if n else None,
            }

    def _run(self) -> None:
        started = time.perf_counter()
        try:
            self._text_reader.load()
            self._detector.load()
        except Exception as exc:
            log.exception("Could not load vision models")
            with self._lock:
                self._error = f"model loading failed: {exc}"
            return
        with self._lock:
            self._ready = True
            self._load_seconds = round(time.perf_counter() - started, 1)

        while not self._stop.is_set():
            try:
                frame = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                result = analyze(frame.image, self._text_reader, self._detector)
            except Exception:
                log.exception("Analysis of frame %s failed", frame.id)
                continue
            self._store.set_analysis(frame.id, result)
            with self._lock:
                self._analyzed += 1
                self._total_ocr_ms += result.ocr_ms
                self._total_detect_ms += result.detect_ms

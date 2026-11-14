"""Runs OCR, object detection and CLIP embedding on kept frames in a background thread.

Models are slow compared with frame selection, so they get their own worker.
If it falls behind, the oldest waiting frames are dropped: answers should be
about what is in front of the user now, not a backlog.
"""

import logging
import queue
import threading
import time
from collections.abc import Callable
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


class EmbedderLike(Protocol):
    def load(self) -> None: ...
    def embed_image(self, image: np.ndarray) -> np.ndarray: ...
    def embed_text(self, text: str) -> np.ndarray: ...


class FrameLike(Protocol):
    id: int
    image: np.ndarray


class AnalysisStore(Protocol):
    def set_analysis(self, frame_id: int, analysis: FrameAnalysis) -> None: ...
    def set_embedding(self, frame_id: int, embedding: np.ndarray) -> None: ...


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
        embedder: EmbedderLike | None = None,
    ) -> None:
        self._store = store
        self._text_reader = text_reader
        self._detector = detector
        self.embedder = embedder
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
        self._embedder_ready = False
        self._embedder_error: str | None = None
        self._embedded = 0
        self._total_embed_ms = 0.0
        self.on_analyzed: Callable[[FrameLike, FrameAnalysis], object] | None = None  # e.g. proactive warnings

    @property
    def embedder_ready(self) -> bool:
        with self._lock:
            return self._embedder_ready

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
                "embeddings": {
                    "enabled": self.embedder is not None,
                    "ready": self._embedder_ready,
                    "error": self._embedder_error,
                    "embedded": self._embedded,
                    "avg_embed_ms": round(self._total_embed_ms / self._embedded, 1) if self._embedded else None,
                },
            }

    def _load_embedder(self) -> None:
        try:
            self.embedder.load()
        except Exception as exc:
            log.exception("Could not load the CLIP model; search by meaning is off")
            with self._lock:
                self._embedder_error = f"model loading failed: {exc}"
            return
        with self._lock:
            self._embedder_ready = True

    def _embed(self, frame: FrameLike) -> None:
        started = time.perf_counter()
        try:
            embedding = self.embedder.embed_image(frame.image)
        except Exception:
            log.exception("Embedding of frame %s failed", frame.id)
            return
        self._store.set_embedding(frame.id, embedding)
        with self._lock:
            self._embedded += 1
            self._total_embed_ms += (time.perf_counter() - started) * 1000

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
        if self.embedder:
            # Own thread, so a slow first download or a failure never holds up OCR and detection. Started
            # only now: importing torchvision from two threads at once deadlocks Python's import lock.
            threading.Thread(target=self._load_embedder, name="embedder-loader", daemon=True).start()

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
            if self.on_analyzed:
                try:
                    self.on_analyzed(frame, result)
                except Exception:
                    log.exception("on_analyzed failed for frame %s", frame.id)
            with self._lock:
                self._analyzed += 1
                self._total_ocr_ms += result.ocr_ms
                self._total_detect_ms += result.detect_ms
            if self.embedder_ready:
                self._embed(frame)

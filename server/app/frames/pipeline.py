"""Samples the live stream, keeps the useful frames and enhances them.

Kept frames go into an in-memory ring buffer for now; Phase 4 stores them in
the database together with OCR text and detected objects.
"""

import logging
import threading
import time
from collections import Counter, deque
from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np

from app.frames.enhance import EnhanceConfig, correct_lighting, needs_lighting_fix, sharpen_if_soft
from app.frames.quality import FrameMetrics, measure
from app.frames.selector import Decision, FrameSelector, Reason
from app.stream.reader import StreamReader
from app.vision.results import FrameAnalysis

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class KeptFrame:
    id: int
    timestamp: float  # When the frame was received from the stream
    image: np.ndarray  # Enhanced image, ready for OCR and object detection
    metrics: FrameMetrics  # Measured after lighting correction
    reason: Reason
    enhancements: tuple[str, ...]
    analysis: FrameAnalysis | None = None  # OCR text and objects, filled in by the analyzer


class FrameStore:
    """Thread-safe ring buffer of the most recent kept frames."""

    def __init__(self, capacity: int) -> None:
        self._frames: deque[KeptFrame] = deque(maxlen=capacity)
        self._lock = threading.Lock()
        self._next_id = 1

    def add(self, timestamp: float, image: np.ndarray, metrics: FrameMetrics, reason: Reason, enhancements: list[str]) -> KeptFrame:
        with self._lock:
            frame = KeptFrame(self._next_id, timestamp, image, metrics, reason, tuple(enhancements))
            self._next_id += 1
            self._frames.append(frame)
            return frame

    def recent(self, limit: int) -> list[KeptFrame]:
        """Newest first."""
        with self._lock:
            return list(reversed(self._frames))[:limit]

    def get(self, frame_id: int) -> KeptFrame | None:
        with self._lock:
            return next((f for f in self._frames if f.id == frame_id), None)

    def set_analysis(self, frame_id: int, analysis: FrameAnalysis) -> None:
        """Attaches OCR/object results. Does nothing if the frame has already left the buffer."""
        with self._lock:
            for i, frame in enumerate(self._frames):
                if frame.id == frame_id:
                    self._frames[i] = replace(frame, analysis=analysis)
                    return

    def __len__(self) -> int:
        with self._lock:
            return len(self._frames)


def process_frame(
    image: np.ndarray, timestamp: float, selector: FrameSelector, enhance_config: EnhanceConfig
) -> tuple[Decision, np.ndarray, FrameMetrics, list[str]]:
    """Measures, lighting-corrects, judges and (if kept) sharpens one frame."""
    metrics = measure(image)
    if selector.is_too_dark(metrics):
        return Decision(False, Reason.TOO_DARK), image, metrics, []

    steps: list[str] = []
    if needs_lighting_fix(metrics, enhance_config):
        # Judge the corrected frame: a dark frame looks blurry until it is brightened.
        # Keep the original hash: CLAHE adapts per region, so the same scene would hash
        # differently every frame and look "new".
        image, steps = correct_lighting(image, metrics, enhance_config)
        metrics = replace(measure(image), dhash=metrics.dhash)

    decision = selector.evaluate(metrics, timestamp)
    if decision.keep:
        image, sharpen_steps = sharpen_if_soft(image, metrics, enhance_config)
        steps += sharpen_steps
    return decision, image, metrics, steps


class FrameProcessor:
    def __init__(
        self,
        reader: StreamReader,
        store: FrameStore,
        selector: FrameSelector | None = None,
        enhance_config: EnhanceConfig | None = None,
        sample_fps: float = 5.0,
        on_kept: Callable[[KeptFrame], None] | None = None,
    ) -> None:
        self._reader = reader
        self.store = store
        self._on_kept = on_kept
        self._selector = selector or FrameSelector()
        self._enhance_config = enhance_config or EnhanceConfig()
        self.sample_fps = sample_fps
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._outcomes: Counter[str] = Counter()
        self._enhanced = 0
        self._total_ms = 0.0
        self._last_index: int | None = None

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="frame-processor", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)

    def stats(self) -> dict:
        with self._lock:
            evaluated = sum(self._outcomes.values())
            kept = sum(n for reason, n in self._outcomes.items() if reason.startswith("kept"))
            return {
                "sample_fps": self.sample_fps,
                "evaluated": evaluated,
                "kept": kept,
                "enhanced": self._enhanced,
                "outcomes": dict(self._outcomes),
                "avg_processing_ms": round(self._total_ms / evaluated, 1) if evaluated else None,
                "stored": len(self.store),
            }

    def step(self) -> KeptFrame | None:
        """Processes the reader's latest frame if it is new. Returns the frame if it was kept."""
        frame = self._reader.latest()
        if frame is None or frame.index == self._last_index:
            return None
        self._last_index = frame.index

        started = time.perf_counter()
        decision, image, metrics, steps = process_frame(frame.image, frame.timestamp, self._selector, self._enhance_config)
        elapsed_ms = (time.perf_counter() - started) * 1000

        kept = self.store.add(frame.timestamp, image, metrics, decision.reason, steps) if decision.keep else None
        with self._lock:
            self._outcomes[decision.reason] += 1
            self._total_ms += elapsed_ms
            if kept and steps:
                self._enhanced += 1
        if kept and self._on_kept:
            self._on_kept(kept)
        return kept

    def _run(self) -> None:
        interval = 1.0 / self.sample_fps
        while not self._stop.wait(interval):
            try:
                self.step()
            except Exception:
                log.exception("Frame processing failed")

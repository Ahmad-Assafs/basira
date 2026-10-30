"""Reads frames from the RTSP stream in a background thread.

The reader always keeps only the most recent frame, so consumers (frame
selection, snapshots) never fall behind the live stream. If the stream drops
or the phone is not publishing yet, it keeps retrying.
"""

import logging
import os
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

# Must be set before OpenCV opens the stream: RTSP over TCP, matching the MediaMTX config
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")
# Hide FFmpeg/OpenCV decoder warnings (e.g. a damaged block after packet loss, which the
# decoder conceals by itself). Connection problems are still logged by this module.
# Set both to their defaults in .env when debugging the stream.
os.environ.setdefault("OPENCV_FFMPEG_LOGLEVEL", "-8")
os.environ.setdefault("OPENCV_LOG_LEVEL", "SILENT")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

log = logging.getLogger(__name__)

OPEN_TIMEOUT_MS = 5000
READ_TIMEOUT_MS = 5000
# After this long without a frame, the stream is reported as stalled (fps 0)
STALE_AFTER_S = 2.0


class Capture(Protocol):
    """The subset of cv2.VideoCapture the reader uses (lets tests pass a fake)."""

    def isOpened(self) -> bool: ...
    def read(self) -> tuple[bool, np.ndarray | None]: ...
    def release(self) -> None: ...


def open_capture(url: str) -> Capture:
    return cv2.VideoCapture(
        url,
        cv2.CAP_FFMPEG,
        [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, OPEN_TIMEOUT_MS, cv2.CAP_PROP_READ_TIMEOUT_MSEC, READ_TIMEOUT_MS],
    )


@dataclass(frozen=True)
class Frame:
    image: np.ndarray  # BGR, as returned by OpenCV
    timestamp: float  # Unix time the frame was received
    index: int  # Increases by one per frame since the reader started


@dataclass(frozen=True)
class StreamStatus:
    url: str
    connected: bool
    fps: float
    frames_received: int
    width: int | None
    height: int | None
    last_frame_at: float | None
    reconnects: int
    error: str | None


class StreamReader:
    def __init__(
        self,
        url: str,
        capture_factory: Callable[[str], Capture] = open_capture,
        reconnect_delay: float = 2.0,
        fps_window: int = 30,
    ) -> None:
        self.url = url
        self._capture_factory = capture_factory
        self._reconnect_delay = reconnect_delay
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

        self._latest: Frame | None = None
        self._frame_times: deque[float] = deque(maxlen=fps_window)
        self._frames_received = 0
        self._connected = False
        self._reconnects = 0
        self._error: str | None = None

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="stream-reader", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=READ_TIMEOUT_MS / 1000 + 1)

    def latest(self) -> Frame | None:
        with self._lock:
            return self._latest

    def status(self) -> StreamStatus:
        with self._lock:
            latest = self._latest
            times = list(self._frame_times)
            last_at = latest.timestamp if latest else None
            fps = 0.0
            if len(times) >= 2 and time.time() - times[-1] < STALE_AFTER_S:
                fps = (len(times) - 1) / (times[-1] - times[0])
            height, width = latest.image.shape[:2] if latest else (None, None)
            return StreamStatus(
                url=self.url,
                connected=self._connected,
                fps=round(fps, 1),
                frames_received=self._frames_received,
                width=width,
                height=height,
                last_frame_at=last_at,
                reconnects=self._reconnects,
                error=self._error,
            )

    def _run(self) -> None:
        first_attempt = True
        while not self._stop.is_set():
            if not first_attempt:
                self._stop.wait(self._reconnect_delay)
                if self._stop.is_set():
                    break
                with self._lock:
                    self._reconnects += 1
            first_attempt = False

            cap = self._capture_factory(self.url)
            try:
                if not cap.isOpened():
                    self._set_disconnected(
                        "cannot open stream: nothing is publishing, or the video is not H.264/VP8 "
                        "(see http://localhost:9997/v3/paths/list)"
                    )
                    continue
                log.info("Connected to %s", self.url)
                with self._lock:
                    self._connected = True
                    self._error = None
                self._read_until_failure(cap)
            finally:
                cap.release()

    def _read_until_failure(self, cap: Capture) -> None:
        while not self._stop.is_set():
            ok, image = cap.read()
            if not ok or image is None:
                self._set_disconnected("stream ended or timed out")
                return
            now = time.time()
            with self._lock:
                self._latest = Frame(image=image, timestamp=now, index=self._frames_received)
                self._frames_received += 1
                self._frame_times.append(now)

    def _set_disconnected(self, error: str) -> None:
        log.info("Stream %s: %s", self.url, error)
        with self._lock:
            self._connected = False
            self._error = error
            self._frame_times.clear()

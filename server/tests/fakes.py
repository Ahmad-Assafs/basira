import threading
import time

import numpy as np


class FakeCapture:
    """Stands in for cv2.VideoCapture: yields `frames` frames, then reports the stream ended."""

    def __init__(
        self, frames: int, opened: bool = True, width: int = 64, height: int = 48, image: np.ndarray | None = None
    ) -> None:
        self._remaining = frames
        self._opened = opened
        self._image = image if image is not None else np.full((height, width, 3), 128, dtype=np.uint8)
        self.released = False

    def isOpened(self) -> bool:
        return self._opened

    def read(self):
        if self._remaining <= 0:
            return False, None
        self._remaining -= 1
        time.sleep(0.005)
        return True, self._image.copy()

    def release(self) -> None:
        self.released = True


class FakeCaptureFactory:
    """Returns the given captures one per connection attempt, then captures that never open."""

    def __init__(self, *captures: FakeCapture) -> None:
        self._captures = list(captures)
        self._lock = threading.Lock()
        self.calls = 0
        self.created: list[FakeCapture] = []

    def __call__(self, url: str) -> FakeCapture:
        with self._lock:
            self.calls += 1
            cap = self._captures.pop(0) if self._captures else FakeCapture(0, opened=False)
            self.created.append(cap)
            return cap


def wait_until(condition, timeout: float = 2.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if condition():
            return True
        time.sleep(0.01)
    return False

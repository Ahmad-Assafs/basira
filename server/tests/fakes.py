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


class FakeTextReader:
    def __init__(self, items=(), fail_on_load: bool = False) -> None:
        self.items = list(items)
        self.fail_on_load = fail_on_load
        self.calls = 0

    def load(self) -> None:
        if self.fail_on_load:
            raise RuntimeError("no model")

    def read(self, image):
        self.calls += 1
        return list(self.items)


class FakeDetector:
    def __init__(self, objects=()) -> None:
        self.objects = list(objects)

    def load(self) -> None:
        pass

    def detect(self, image):
        return list(self.objects)


COLOR_CHANNELS = {"blue": 0, "green": 1, "red": 2}  # BGR, like OpenCV images


class FakeEmbedder:
    """Embeds an image as its average colour, and the words red/green/blue as pure colours,
    so "red" lands nearest the reddest frame, like CLIP would."""

    def __init__(self, fail_on_load: bool = False) -> None:
        self.fail_on_load = fail_on_load

    def load(self) -> None:
        if self.fail_on_load:
            raise RuntimeError("no model")

    def embed_image(self, image) -> np.ndarray:
        vector = np.zeros(512, np.float32)
        vector[:3] = image.reshape(-1, 3).mean(axis=0)
        return vector / np.linalg.norm(vector)

    def embed_text(self, text: str) -> np.ndarray:
        vector = np.zeros(512, np.float32)
        vector[COLOR_CHANNELS[text]] = 1.0
        return vector


def solid(color: str, size: int = 64) -> np.ndarray:
    """A mostly-`color` image (a little of the others, so similarities differ)."""
    image = np.full((size, size, 3), 40, np.uint8)
    image[:, :, COLOR_CHANNELS[color]] = 220
    return image


def wait_until(condition, timeout: float = 2.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if condition():
            return True
        time.sleep(0.01)
    return False

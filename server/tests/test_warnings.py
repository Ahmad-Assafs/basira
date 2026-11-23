from types import SimpleNamespace

import numpy as np

from fastapi.testclient import TestClient

from app.assistant.safety import remove_safety_claims
from app.assistant.warnings import NAMES, WHERE, Warnings, estimate_distance, warning_text
from app.db.memory import MemoryFrameStore
from app.main import create_app
from app.stream.reader import StreamReader
from app.vision.results import DetectedObject, FrameAnalysis
from tests.fakes import FakeCaptureFactory
from tests.test_db import CHAIR, PERSON

CAR_LEFT = DetectedObject("car", 0.8, (0, 0, 300, 400), "left", 0.3)
FAINT_PERSON = DetectedObject("person", 0.3, (200, 50, 400, 700), "center", 0.2)
CUP = DetectedObject("cup", 0.9, (200, 50, 400, 700), "center", 0.4)  # Big, but not an obstacle


def analysis(*objects) -> FrameAnalysis:
    return FrameAnalysis(texts=(), objects=tuple(objects), ocr_ms=0.0, detect_ms=0.0)


def frame(frame_id, timestamp):
    return SimpleNamespace(id=frame_id, timestamp=timestamp, image=np.zeros((720, 1280, 3), np.uint8))


def test_close_obstacles_are_announced_biggest_first():
    now = [100.0]
    warnings = Warnings(clock=lambda: now[0])
    new = warnings.check(frame(1, 100.0), analysis(PERSON, CAR_LEFT, CHAIR, FAINT_PERSON, CUP))
    assert [(w.label, w.position) for w in new] == [("car", "left"), ("person", "center")]  # Chair too small
    assert new[0].text == {"en": "Careful: a car on your left.", "fr": "Attention : une voiture à votre gauche.",
                           "ar": "انتبه: سيارة على يسارك."}


def test_same_obstacle_is_not_repeated_until_later():
    now = [100.0]
    warnings = Warnings(clock=lambda: now[0])
    assert warnings.check(frame(1, 100.0), analysis(PERSON))
    now[0] = 105.0
    assert not warnings.check(frame(2, 105.0), analysis(PERSON))
    now[0] = 109.0
    assert warnings.check(frame(3, 109.0), analysis(PERSON))


def test_frames_that_waited_too_long_are_ignored():
    warnings = Warnings(clock=lambda: 100.0)
    assert not warnings.check(frame(1, 90.0), analysis(PERSON))


def test_since_returns_only_newer_warnings():
    now = [100.0]
    warnings = Warnings(clock=lambda: now[0])
    assert warnings.since(None) == {"last_id": 0, "warnings": []}
    warnings.check(frame(1, 100.0), analysis(PERSON, CAR_LEFT))
    assert warnings.since(None) == {"last_id": 2, "warnings": []}  # A phone that just connected
    assert [w["id"] for w in warnings.since(1)["warnings"]] == [2]


def test_warnings_never_claim_safety():
    for label in NAMES:
        for position in WHERE:
            for distance in (None, 0.6, 2.4):
                for lang, text in warning_text(label, position, distance).items():
                    assert remove_safety_claims(text, lang) == (text, False)


def test_distance_from_box_height():
    # 1280 px long side, 66 degree view: focal ~986 px. A 1.7 m person 400 px tall is ~4.2 m away
    assert round(estimate_distance("person", (500, 100, 700, 500), 1280, 720, 66.0), 1) == 4.2
    assert estimate_distance("person", (500, 0, 700, 500), 1280, 720, 66.0) is None  # Head cut off
    assert estimate_distance("person", (500, 100, 700, 720), 1280, 720, 66.0) is None  # Feet cut off


def test_distance_is_spoken_in_each_language():
    assert warning_text("person", "center", 1.6) == {
        "en": "Careful: a person ahead, about 1.5 metres away.",
        "fr": "Attention : une personne devant vous, à environ 1,5 mètres.",
        "ar": "انتبه: شخص أمامك، على بعد حوالي 1.5 متر.",
    }
    assert warning_text("chair", "left", 0.7)["en"] == "Careful: a chair on your left, less than a metre away."
    assert warning_text("chair", "left")["en"] == "Careful: a chair on your left."


def test_warnings_endpoint():
    reader = StreamReader("rtsp://test", capture_factory=FakeCaptureFactory([]))
    client = TestClient(create_app(reader, analyzer=None, store=MemoryFrameStore(5)))
    assert client.get("/ask/warnings").json() == {"last_id": 0, "warnings": []}
    assert client.get("/ask/warnings?after=0").status_code == 200

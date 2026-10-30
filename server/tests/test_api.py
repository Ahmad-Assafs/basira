import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.frames.pipeline import FrameStore
from app.main import create_app
from app.stream.reader import StreamReader
from app.vision.analyzer import FrameAnalyzer
from app.vision.results import DetectedObject, TextItem
from tests.fakes import FakeCapture, FakeCaptureFactory, FakeDetector, FakeTextReader, wait_until
from tests.images import scene


def client_with(*captures: FakeCapture) -> tuple[TestClient, StreamReader]:
    reader = StreamReader("rtsp://test/live", capture_factory=FakeCaptureFactory(*captures), reconnect_delay=0.01)
    store = FrameStore(50)
    analyzer = FrameAnalyzer(
        store,
        FakeTextReader([TextItem("EXIT", 0.9, (10, 10, 100, 40), "en")]),
        FakeDetector([DetectedObject("door", 0.8, (200, 50, 400, 700), "center", 0.2)]),
    )
    return TestClient(create_app(reader, analyzer=analyzer, store=store)), reader


def test_health():
    client, _ = client_with()
    with client:
        assert client.get("/health").json() == {"status": "ok"}


def test_status_while_disconnected():
    client, _ = client_with(FakeCapture(0, opened=False))
    with client:
        body = client.get("/stream/status").json()
        assert body["connected"] is False
        assert body["url"] == "rtsp://test/live"


def test_snapshot_404_before_first_frame():
    client, _ = client_with(FakeCapture(0, opened=False))
    with client:
        assert client.get("/stream/snapshot.jpg").status_code == 404


def test_snapshot_returns_jpeg_of_latest_frame():
    client, reader = client_with(FakeCapture(1000, width=320, height=240))
    with client:
        assert wait_until(lambda: reader.latest() is not None)
        response = client.get("/stream/snapshot.jpg")
        assert response.status_code == 200
        assert response.headers["content-type"] == "image/jpeg"
        image = cv2.imdecode(np.frombuffer(response.content, np.uint8), cv2.IMREAD_COLOR)
        assert image.shape == (240, 320, 3)


def test_frames_empty_before_stream():
    client, _ = client_with(FakeCapture(0, opened=False))
    with client:
        assert client.get("/frames").json() == []
        assert client.get("/frames/stats").json()["evaluated"] == 0
        assert client.get("/frames/1.jpg").status_code == 404


def test_frames_lists_kept_frame_with_image():
    client, _ = client_with(FakeCapture(100_000, image=scene()))
    with client:
        assert wait_until(lambda: client.get("/frames").json() != [], timeout=3)
        frame = client.get("/frames").json()[0]
        assert frame["reason"] == "kept_new"
        assert frame["metrics"]["sharpness"] > 60
        image = client.get(frame["image_url"])
        assert image.status_code == 200
        assert image.headers["content-type"] == "image/jpeg"
        stats = client.get("/frames/stats").json()
        assert stats["kept"] >= 1


def test_kept_frames_get_text_and_objects():
    client, _ = client_with(FakeCapture(100_000, image=scene()))
    with client:
        def analyzed():
            frames = client.get("/frames").json()
            return frames and frames[-1]["analysis"] is not None

        assert wait_until(analyzed, timeout=3)
        frame = client.get("/frames").json()[-1]
        assert frame["analysis"]["texts"][0]["text"] == "EXIT"
        assert frame["analysis"]["objects"][0]["label"] == "door"
        annotated = client.get(frame["annotated_url"])
        assert annotated.status_code == 200
        assert annotated.headers["content-type"] == "image/jpeg"
        assert client.get("/frames/stats").json()["analysis"]["analyzed"] >= 1

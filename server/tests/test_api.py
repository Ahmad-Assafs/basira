import time
from datetime import datetime

import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.db.memory import MemoryFrameStore
from app.main import create_app
from app.stream.reader import StreamReader
from app.vision.analyzer import FrameAnalyzer
from app.vision.results import DetectedObject, TextItem
from tests.fakes import FakeCapture, FakeCaptureFactory, FakeDetector, FakeEmbedder, FakeTextReader, wait_until
from tests.images import scene
from tests.test_db import CHAIR, EXIT, EXIT_AR, PERSON, add_colored, fill


def client_with(*captures: FakeCapture) -> tuple[TestClient, StreamReader]:
    reader = StreamReader("rtsp://test/live", capture_factory=FakeCaptureFactory(*captures), reconnect_delay=0.01)
    store = MemoryFrameStore(50)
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


def test_frames_search_filters():
    store = MemoryFrameStore(10)
    now = time.time()
    old, new = fill(store, [(now - 600, [EXIT], [PERSON]), (now - 60, [EXIT_AR], [CHAIR])])
    reader = StreamReader("rtsp://test/live", capture_factory=FakeCaptureFactory(), reconnect_delay=0.01)
    client = TestClient(create_app(reader, analyzer=FrameAnalyzer(store, FakeTextReader(), FakeDetector()), store=store))
    with client:
        def found(**params):
            return [f["id"] for f in client.get("/frames", params=params).json()]

        assert found() == [new, old]
        assert found(minutes=5) == [new]
        assert found(text="exit") == [old]
        assert found(text="مخرج") == [new]
        assert found(object="chair") == [new]
        assert found(object="person", minutes=5) == []
        start = datetime.fromtimestamp(now - 120).isoformat()
        assert found(start=start) == [new]
        assert found(end=start) == [old]
        frame = client.get(f"/frames/{old}").json()
        assert frame["analysis"]["texts"][0]["text"] == "EXIT"
        assert frame["captured_at"].startswith(datetime.fromtimestamp(now - 600).strftime("%Y-%m-%dT%H:%M"))
        assert client.get("/frames/999").status_code == 404
        assert client.get("/frames", params={"minutes": 0}).status_code == 422


def test_search_by_meaning():
    store = MemoryFrameStore(10)
    embedder = FakeEmbedder()
    red, blue = add_colored(store, embedder, [("red", time.time() - 600), ("blue", time.time() - 60)])
    reader = StreamReader("rtsp://test/live", capture_factory=FakeCaptureFactory(), reconnect_delay=0.01)
    analyzer = FrameAnalyzer(store, FakeTextReader(), FakeDetector(), embedder=embedder)
    with TestClient(create_app(reader, analyzer=analyzer, store=store)) as client:
        assert wait_until(lambda: analyzer.embedder_ready)
        results = client.get("/frames/search", params={"q": "red"}).json()
        assert [r["id"] for r in results] == [red, blue]
        assert results[0]["similarity"] > 0.9 and results[0]["image_url"] == f"/frames/{red}.jpg"
        assert [r["id"] for r in client.get("/frames/search", params={"q": "red", "minutes": 5}).json()] == [blue]
        assert [r["id"] for r in client.get("/frames/search", params={"q": "red", "min_similarity": 0.5}).json()] == [red]
        assert client.get("/frames/search").status_code == 422  # q is required


def test_search_by_meaning_unavailable_without_clip():
    client, _ = client_with(FakeCapture(0, opened=False))  # Analyzer without an embedder
    with client:
        response = client.get("/frames/search", params={"q": "a door"})
        assert response.status_code == 503


def test_stats_include_retention():
    client, _ = client_with(FakeCapture(0, opened=False))
    with client:
        retention = client.get("/frames/stats").json()["retention"]
        assert retention["enabled"] and retention["max_age_minutes"] == 30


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

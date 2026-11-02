import numpy as np

from app.db.images import ImageFiles
from app.db.memory import MemoryFrameStore
from app.db.records import FrameQuery
from app.db.retention import RetentionJob
from app.frames.quality import measure
from app.frames.selector import Reason
from app.vision.results import DetectedObject, FrameAnalysis, TextItem
from tests.fakes import FakeEmbedder, solid
from tests.images import scene

EXIT = TextItem("EXIT", 0.99, (10, 10, 100, 40), "en")
EXIT_AR = TextItem("مخرج الطوارئ", 0.95, (10, 50, 100, 80), "ar")
PERSON = DetectedObject("person", 0.9, (200, 50, 400, 700), "center", 0.2)
CHAIR = DetectedObject("chair", 0.6, (500, 300, 600, 500), "right", 0.05)


def fill(store, items):
    """Adds frames at the given times with the given text and objects; returns their ids."""
    ids = []
    for timestamp, texts, objects in items:
        frame = store.add(timestamp, scene(), measure(scene()), Reason.KEPT_NEW, [])
        store.set_analysis(frame.id, FrameAnalysis(tuple(texts), tuple(objects), 1.0, 1.0))
        ids.append(frame.id)
    return ids


def ids(frames):
    return [f.id for f in frames]


def test_memory_search_filters():
    store = MemoryFrameStore(10)
    a, b, c = fill(store, [(100, [EXIT], [PERSON]), (200, [EXIT_AR], [CHAIR]), (300, [], [PERSON, CHAIR])])
    assert ids(store.search(FrameQuery())) == [c, b, a]
    assert ids(store.search(FrameQuery(limit=2))) == [c, b]
    assert ids(store.search(FrameQuery(start=150, end=300))) == [b]
    assert ids(store.search(FrameQuery(text="exit"))) == [a]
    assert ids(store.search(FrameQuery(text="مخرج"))) == [b]
    assert ids(store.search(FrameQuery(object="Chair"))) == [c, b]
    assert ids(store.search(FrameQuery(object="person", text="exit"))) == [a]
    assert store.search(FrameQuery(object="dog")) == []


def add_colored(store, embedder, colors_and_times):
    """Adds frames with the fake embedding of a solid colour; returns their ids."""
    ids = []
    for color, timestamp in colors_and_times:
        image = solid(color)
        frame = store.add(timestamp, image, measure(scene()), Reason.KEPT_NEW, [])
        store.set_embedding(frame.id, embedder.embed_image(image))
        ids.append(frame.id)
    return ids


def test_memory_search_similar_ranks_by_meaning():
    store, embedder = MemoryFrameStore(10), FakeEmbedder()
    red, blue, green = add_colored(store, embedder, [("red", 100), ("blue", 200), ("green", 300)])
    store.add(400, scene(), measure(scene()), Reason.KEPT_NEW, [])  # No embedding yet: never returned
    results = store.search_similar(embedder.embed_text("red"), FrameQuery())
    assert results[0].frame.id == red
    assert {r.frame.id for r in results[1:]} == {blue, green}
    assert results[0].similarity > 0.9 > 0.3 > results[1].similarity
    # Filters still apply: without the red frame, the best match is much weaker
    filtered = store.search_similar(embedder.embed_text("red"), FrameQuery(start=150))
    assert {r.frame.id for r in filtered} == {blue, green}
    assert [r.frame.id for r in store.search_similar(embedder.embed_text("blue"), FrameQuery(limit=1))] == [blue]
    store.delete_before(150)
    assert store.search_similar(embedder.embed_text("red"), FrameQuery())[0].frame.id != red


def test_memory_delete_before():
    store = MemoryFrameStore(10)
    a, b, c = fill(store, [(100, [], []), (200, [], []), (300, [], [])])
    assert store.delete_before(250) == 2
    assert ids(store.search(FrameQuery())) == [c]
    assert store.get(a) is None and store.count() == 1


def test_image_files_round_trip_and_cleanup(tmp_path):
    files = ImageFiles(tmp_path)
    image = scene()
    path = files.save(7, 1_793_400_000.0, image)
    assert path.endswith("/00000007.jpg")
    loaded = files.load(path)
    assert loaded.shape == image.shape
    assert np.abs(loaded.astype(int) - image.astype(int)).mean() < 3  # JPEG is lossy
    files.delete(path)
    assert files.load(path) is None
    assert list(tmp_path.iterdir()) == []  # Empty day folder removed too
    files.delete(path)  # Already gone: no error


def test_retention_deletes_frames_older_than_window():
    store = MemoryFrameStore(10)
    fill(store, [(1000, [], []), (1500, [], []), (1900, [], [])])
    job = RetentionJob(store, max_age_minutes=10, clock=lambda: 2000.0)  # Cutoff 1400
    assert job.run_once() == 1
    assert store.count() == 2
    stats = job.stats()
    assert stats["deleted"] == 1 and stats["last_run_at"] == 2000.0 and stats["error"] is None


def test_retention_reports_errors():
    class Broken:
        def delete_before(self, timestamp):
            raise RuntimeError("database down")

    job = RetentionJob(Broken(), max_age_minutes=10)
    assert job.run_once() == 0
    assert job.stats()["error"] == "database down"


def test_retention_disabled_with_zero():
    job = RetentionJob(MemoryFrameStore(1), max_age_minutes=0)
    job.start()
    assert not job.enabled and job._thread is None

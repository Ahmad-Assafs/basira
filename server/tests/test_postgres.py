"""PostgresFrameStore against a real database (basira_test), skipped if Docker isn't running."""

import os
from dataclasses import replace
from urllib.parse import urlsplit, urlunsplit

import psycopg
import pytest
from dotenv import dotenv_values

from app.config import REPO_ROOT
from app.db.images import ImageFiles
from app.db.postgres import PostgresFrameStore
from app.db.records import FrameQuery, QARecord
from app.frames.quality import FrameMetrics, measure
from app.frames.selector import Reason
from app.vision.results import FrameAnalysis
from tests.fakes import FakeEmbedder
from tests.images import scene
from tests.test_db import CHAIR, EXIT, EXIT_AR, PERSON, add_colored, fill, ids


def test_database_url() -> str | None:
    url = os.environ.get("TEST_DATABASE_URL") or dotenv_values(REPO_ROOT / ".env").get("DATABASE_URL")
    if not url:
        return None
    parts = urlsplit(url)
    return urlunsplit(parts._replace(path="/basira_test"))


def create_test_database(url: str) -> bool:
    admin = urlunsplit(urlsplit(url)._replace(path="/postgres"))
    try:
        with psycopg.connect(admin, autocommit=True, connect_timeout=3) as conn:
            if not conn.execute("SELECT 1 FROM pg_database WHERE datname = 'basira_test'").fetchone():
                conn.execute("CREATE DATABASE basira_test")
        return True
    except psycopg.OperationalError:
        return False


URL = test_database_url()
pytestmark = pytest.mark.skipif(
    URL is None or not create_test_database(URL), reason="PostgreSQL not reachable (start Docker to run these)"
)
test_database_url.__test__ = False  # Not a test, despite the name


@pytest.fixture
def store(tmp_path):
    store = PostgresFrameStore(URL, ImageFiles(tmp_path / "frames"), max_connections=2)
    store.open()
    with psycopg.connect(URL, autocommit=True) as conn:
        conn.execute("TRUNCATE frames, qa_history RESTART IDENTITY CASCADE")
    yield store
    store.close()


def test_add_stores_row_and_image(store, tmp_path):
    image = scene()
    metrics = measure(image)
    frame = store.add(1_793_400_000.5, image, metrics, Reason.KEPT_NEW, ["brighten", "sharpen"])
    loaded = store.get(frame.id)
    assert loaded.timestamp == pytest.approx(1_793_400_000.5)
    assert loaded.reason is Reason.KEPT_NEW
    assert loaded.enhancements == ("brighten", "sharpen")
    assert loaded.metrics == metrics
    assert loaded.analysis is None and loaded.image is None
    assert store.image(frame.id).shape == image.shape
    assert len(list((tmp_path / "frames").rglob("*.jpg"))) == 1
    assert store.count() == 1


def test_metrics_keep_full_64_bit_hash(store):
    metrics = FrameMetrics(100.0, 120.0, 40.0, 0.05, 0xFFFF_FFFF_FFFF_FFFF)
    frame = store.add(1.0, scene(), metrics, Reason.KEPT_REFRESH, [])
    assert store.get(frame.id).metrics.dhash == 0xFFFF_FFFF_FFFF_FFFF


def test_analysis_round_trip(store):
    (frame_id,) = fill(store, [(1000, [EXIT, EXIT_AR], [PERSON, CHAIR])])
    analysis = store.get(frame_id).analysis
    assert analysis.texts == (EXIT, EXIT_AR)
    assert [o.label for o in analysis.objects] == ["person", "chair"]
    assert analysis.objects[0].position == "center"
    assert analysis.objects[0].box == PERSON.box


def test_search_by_time_text_and_object(store):
    a, b, c = fill(store, [(100, [EXIT], [PERSON]), (200, [EXIT_AR], [CHAIR]), (300, [], [PERSON, CHAIR])])
    assert ids(store.search(FrameQuery())) == [c, b, a]
    assert ids(store.search(FrameQuery(limit=1))) == [c]
    assert ids(store.search(FrameQuery(start=150, end=300))) == [b]
    assert ids(store.search(FrameQuery(text="exit"))) == [a]  # Case-insensitive
    assert ids(store.search(FrameQuery(text="مخرج"))) == [b]  # Arabic
    assert ids(store.search(FrameQuery(object="chair"))) == [c, b]
    assert ids(store.search(FrameQuery(object="person", start=200))) == [c]
    assert store.search(FrameQuery(text="pharmacy")) == []


def test_text_search_tolerates_ocr_mistakes(store):
    (frame_id,) = fill(store, [(100, [replace(EXIT, text="STANOARD")], [])])  # Real misread of a card box
    assert ids(store.search(FrameQuery(text="standard"))) == [frame_id]
    assert store.search(FrameQuery(text="exit")) == []


def test_text_search_treats_wildcards_literally(store):
    fill(store, [(100, [EXIT], [])])
    assert store.search(FrameQuery(text="%")) == []
    assert store.search(FrameQuery(text="_")) == []


def test_delete_before_removes_rows_text_objects_and_images(store, tmp_path):
    a, b = fill(store, [(100, [EXIT], [PERSON]), (300, [EXIT_AR], [CHAIR])])
    assert store.delete_before(200) == 1
    assert store.get(a) is None and store.image(a) is None
    assert ids(store.search(FrameQuery())) == [b]
    assert len(list((tmp_path / "frames").rglob("*.jpg"))) == 1
    with psycopg.connect(URL) as conn:
        assert conn.execute("SELECT count(*) FROM frame_texts WHERE frame_id = %s", (a,)).fetchone()[0] == 0
        assert conn.execute("SELECT count(*) FROM frame_objects WHERE frame_id = %s", (a,)).fetchone()[0] == 0


def test_analysis_for_deleted_frame_is_ignored(store):
    frame = store.add(100, scene(), measure(scene()), Reason.KEPT_NEW, [])
    store.delete_before(200)
    store.set_analysis(frame.id, FrameAnalysis((EXIT,), (), 1.0, 1.0))  # No error
    assert store.count() == 0


def test_search_similar_ranks_by_meaning(store):
    embedder = FakeEmbedder()
    red, blue, green = add_colored(store, embedder, [("red", 100), ("blue", 200), ("green", 300)])
    store.add(400, scene(), measure(scene()), Reason.KEPT_NEW, [])  # No embedding: never returned
    results = store.search_similar(embedder.embed_text("red"), FrameQuery())
    assert results[0].frame.id == red
    assert {r.frame.id for r in results[1:]} == {blue, green}
    assert results[0].similarity == pytest.approx(220 / (220**2 + 2 * 40**2) ** 0.5, abs=1e-4)
    assert {r.frame.id for r in store.search_similar(embedder.embed_text("red"), FrameQuery(start=150))} == {blue, green}
    assert [r.frame.id for r in store.search_similar(embedder.embed_text("green"), FrameQuery(limit=1))] == [green]


def test_search_similar_with_text_filter(store):
    embedder = FakeEmbedder()
    red, blue = add_colored(store, embedder, [("red", 100), ("blue", 200)])
    store.set_analysis(blue, FrameAnalysis((EXIT,), (), 1.0, 1.0))
    results = store.search_similar(embedder.embed_text("red"), FrameQuery(text="exit"))
    assert [r.frame.id for r in results] == [blue]  # The only frame with EXIT, even though red is closer
    assert results[0].frame.analysis.texts == (EXIT,)


def test_qa_history_round_trip(store):
    first = QARecord(0, 1_793_400_000.0, "What is in front of me?", "en", "A door.", "high", (1, 2), {"about_now": True}, (), {"total_ms": 900.0}, "voice")
    second = QARecord(0, 1_793_400_060.0, "وين المخرج؟", "ar", "لست متأكداً.", "low", (), None, ("not_sure",), {}, "text")
    a, b = store.add_qa(first), store.add_qa(second)
    assert a.id and b.id > a.id
    assert store.recent_qa(10) == [b, a]
    assert store.recent_qa(1) == [b]
    assert store.recent_qa(10)[1].plan == {"about_now": True}


def test_schema_can_be_applied_again(store, tmp_path):
    second = PostgresFrameStore(URL, ImageFiles(tmp_path), max_connections=1)
    second.open()  # Tables already exist: every statement is IF NOT EXISTS
    second.close()

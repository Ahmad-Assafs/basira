from types import SimpleNamespace

import numpy as np

from app.db.memory import MemoryFrameStore
from app.frames.pipeline import FrameProcessor
from app.frames.quality import measure
from app.frames.selector import Reason
from app.stream.reader import Frame
from app.vision.analyzer import FrameAnalyzer, analyze
from app.vision.annotate import annotate
from app.vision.objects import horizontal_position
from app.vision.ocr import best_readings, detect_language, quad_to_box, recognizer_groups
from app.vision.results import DetectedObject, FrameAnalysis, TextItem
from tests.fakes import FakeDetector, FakeTextReader, wait_until
from tests.images import scene

EXIT = TextItem("EXIT", 0.95, (100, 100, 300, 160), "en")
EXIT_AR = TextItem("مخرج", 0.9, (100, 200, 300, 260), "ar")
PERSON = DetectedObject("person", 0.88, (500, 100, 700, 700), "center", 0.15)


def test_detect_language():
    assert detect_language("EXIT") == "en"
    assert detect_language("مخرج") == "ar"
    assert detect_language("Room 12 غرفة") == "ar"


def test_quad_to_box():
    assert quad_to_box([[10, 20], [110, 18], [112, 60], [9, 62]]) == (9, 18, 112, 62)


def test_recognizer_groups():
    assert recognizer_groups(["ar", "en"]) == [["ar", "en"], ["en"]]
    assert recognizer_groups(["en"]) == [["en"]]
    assert recognizer_groups(["ar"]) == [["ar"]]


def test_best_readings_keeps_most_confident_per_box():
    box1 = [[0, 0], [10, 0], [10, 5], [0, 5]]
    box2 = [[0, 20], [10, 20], [10, 25], [0, 25]]
    # Arabic model misreads English; English model garbles Arabic with low confidence
    arabic_model = [(box1, "RICYCIF", 0.89), (box2, "مخرج", 0.99)]
    english_model = [(box1, "BICYCLE", 0.97), (box2, "83L", 0.06)]
    assert [r[1] for r in best_readings([arabic_model, english_model])] == ["BICYCLE", "مخرج"]
    assert best_readings([arabic_model]) == arabic_model


def test_horizontal_position():
    assert horizontal_position((0, 0, 100, 10), 900) == "left"
    assert horizontal_position((400, 0, 500, 10), 900) == "center"
    assert horizontal_position((800, 0, 900, 10), 900) == "right"


def test_analyze_combines_text_and_objects():
    result = analyze(scene(), FakeTextReader([EXIT]), FakeDetector([PERSON]))
    assert result.texts == (EXIT,)
    assert result.objects == (PERSON,)
    assert result.ocr_ms >= 0 and result.detect_ms >= 0


def add_frame(store: MemoryFrameStore, t: float = 0.0):
    return store.add(t, scene(), measure(scene()), Reason.KEPT_NEW, [])


def test_store_attaches_analysis():
    store = MemoryFrameStore(5)
    frame = add_frame(store)
    analysis = FrameAnalysis((EXIT,), (), 1.0, 1.0)
    store.set_analysis(frame.id, analysis)
    assert store.get(frame.id).analysis == analysis
    store.set_analysis(999, analysis)  # unknown id: ignored


def test_analyzer_fills_in_kept_frames():
    store = MemoryFrameStore(5)
    analyzer = FrameAnalyzer(store, FakeTextReader([EXIT, EXIT_AR]), FakeDetector([PERSON]))
    analyzer.start()
    try:
        frame = add_frame(store)
        analyzer.submit(frame)
        assert wait_until(lambda: store.get(frame.id).analysis is not None)
        analysis = store.get(frame.id).analysis
        assert [t.text for t in analysis.texts] == ["EXIT", "مخرج"]
        assert analysis.objects[0].label == "person"
        stats = analyzer.stats()
        assert stats["ready"] and stats["analyzed"] == 1
    finally:
        analyzer.stop()


def test_analyzer_drops_oldest_when_behind():
    store = MemoryFrameStore(10)
    analyzer = FrameAnalyzer(store, FakeTextReader(), FakeDetector(), queue_size=2)  # not started
    for t in range(5):
        analyzer.submit(add_frame(store, t))
    stats = analyzer.stats()
    assert stats["queued"] == 2
    assert stats["dropped"] == 3


def test_analyzer_reports_model_loading_error():
    analyzer = FrameAnalyzer(MemoryFrameStore(5), FakeTextReader(fail_on_load=True), FakeDetector())
    analyzer.start()
    try:
        assert wait_until(lambda: analyzer.stats()["error"] is not None)
        assert not analyzer.stats()["ready"]
    finally:
        analyzer.stop()


def test_processor_hands_kept_frames_to_callback():
    received = []
    reader = SimpleNamespace(frame=Frame(scene(1), 0.0, 0))
    reader.latest = lambda: reader.frame
    processor = FrameProcessor(reader, MemoryFrameStore(5), on_kept=received.append)
    processor.step()
    assert [f.id for f in received] == [1]


def test_annotate_draws_boxes_without_changing_original():
    image = scene()
    original = image.copy()
    out = annotate(image, FrameAnalysis((EXIT, EXIT_AR), (PERSON,), 1.0, 1.0))
    assert out.shape == image.shape
    assert not np.array_equal(out, image)
    assert np.array_equal(image, original)

from app.db.memory import MemoryFrameStore
from app.db.records import FrameQuery
from app.frames.enhance import EnhanceConfig
from app.frames.pipeline import FrameProcessor, LiveView, process_frame
from app.frames.quality import measure
from app.frames.selector import FrameSelector, Reason, SelectionConfig
from app.stream.reader import Frame
from tests.images import blank, blurred, darkened, scene, with_noise


def judge(selector: FrameSelector, image, timestamp: float = 0.0):
    decision, out, metrics, steps = process_frame(image, timestamp, selector, EnhanceConfig())
    return decision, out, metrics, steps


def test_first_sharp_frame_is_kept():
    decision, *_ = judge(FrameSelector(), scene())
    assert decision.keep and decision.reason == Reason.KEPT_NEW


def test_rejects_blurry_frame():
    decision, *_ = judge(FrameSelector(), blurred(scene()))
    assert not decision.keep and decision.reason == Reason.BLURRY


def test_rejects_blank_frame():
    decision, *_ = judge(FrameSelector(), blank())
    assert not decision.keep
    assert decision.reason in (Reason.BLURRY, Reason.UNINFORMATIVE)


def test_rejects_frame_too_dark_to_recover():
    decision, *_ = judge(FrameSelector(), darkened(scene(), 0.05))
    assert decision.reason == Reason.TOO_DARK


def test_rejects_near_duplicate_then_refreshes_after_interval():
    selector = FrameSelector(SelectionConfig(max_keep_interval=10))
    assert judge(selector, scene(), 0)[0].keep
    assert judge(selector, with_noise(scene()), 3)[0].reason == Reason.DUPLICATE
    assert judge(selector, with_noise(scene(), seed=2), 11)[0].reason == Reason.KEPT_REFRESH


def test_keeps_new_scene():
    selector = FrameSelector()
    judge(selector, scene(1), 0)
    assert judge(selector, scene(2), 1)[0].reason == Reason.KEPT_NEW


def test_dark_frame_is_brightened_and_kept():
    dark = darkened(scene(), 0.3)
    decision, out, metrics, steps = judge(FrameSelector(), dark)
    assert decision.keep
    assert "brighten" in steps and "contrast" in steps
    assert metrics.brightness > measure(dark).brightness + 30
    assert out.mean() > dark.mean()


def test_dark_frames_of_same_scene_are_duplicates():
    selector = FrameSelector()
    assert judge(selector, darkened(scene(), 0.3), 0)[0].keep
    decision, *_ = judge(selector, darkened(with_noise(scene(), sigma=6), 0.3), 1)
    assert decision.reason == Reason.DUPLICATE


def test_well_lit_sharp_frame_is_not_changed():
    image = scene()
    decision, out, _, steps = judge(FrameSelector(), image)
    assert decision.keep and steps == []
    assert (out == image).all()


class FakeReader:
    def __init__(self) -> None:
        self.frame: Frame | None = None

    def latest(self) -> Frame | None:
        return self.frame


def test_processor_skips_frames_it_already_saw_and_counts_outcomes():
    reader = FakeReader()
    processor = FrameProcessor(reader, MemoryFrameStore(10))
    assert processor.step() is None  # no frame yet

    reader.frame = Frame(scene(1), 0.0, 0)
    kept = processor.step()
    assert kept is not None and kept.id == 1
    assert processor.step() is None  # same frame index again

    reader.frame = Frame(blurred(scene(2)), 1.0, 1)
    assert processor.step() is None

    stats = processor.stats()
    assert stats["evaluated"] == 2
    assert stats["kept"] == 1
    assert stats["outcomes"] == {"kept_new": 1, "blurry": 1}


def test_processor_stores_the_face_blurred_image_and_counts_faces():
    store = MemoryFrameStore(5)
    reader = FakeReader()
    processor = FrameProcessor(reader, store, blur_faces=lambda image: (image * 0, 2))
    reader.frame = Frame(scene(1), 0.0, 0)

    kept = processor.step()

    assert kept is not None and not store.image(kept.id).any()
    assert processor.stats()["faces_blurred"] == 2


def test_processor_hides_cards_after_faces_before_storing():
    store = MemoryFrameStore(5)
    reader = FakeReader()
    calls = []
    processor = FrameProcessor(
        reader, store,
        blur_faces=lambda image: (calls.append("faces") or image, 0),
        blur_sensitive=lambda image: (calls.append("card") or image * 0, 3),
    )
    reader.frame = Frame(scene(1), 0.0, 0)

    kept = processor.step()

    assert calls == ["faces", "card"] and not store.image(kept.id).any()
    assert processor.stats()["sensitive_blurred"] == 3


def test_processor_does_not_store_a_frame_it_could_not_blur():
    def broken(image):
        raise RuntimeError("no model")

    store = MemoryFrameStore(5)
    reader = FakeReader()
    processor = FrameProcessor(reader, store, blur_faces=broken)
    reader.frame = Frame(scene(1), 0.0, 0)

    assert processor.step() is None and store.count() == 0
    assert processor.stats()["kept"] == 1  # Still counted, so the live view stays right


def test_live_view_reports_dark_and_offline():
    now = [100.0]
    reader = FakeReader()
    processor = FrameProcessor(reader, MemoryFrameStore(10), clock=lambda: now[0])
    assert processor.live_view() == LiveView.OFFLINE  # Nothing received yet

    for i in range(4):
        reader.frame = Frame(darkened(scene(), 0.05), now[0], i)
        processor.step()
    assert processor.live_view() == LiveView.DARK

    reader.frame = Frame(scene(), now[0], 10)
    processor.step()
    assert processor.live_view() == LiveView.DARK  # One bright frame among dark ones

    now[0] += 4  # Older outcomes fall out of the window
    for i in range(11, 14):
        reader.frame = Frame(scene(i), now[0], i)
        processor.step()
    assert processor.live_view() == LiveView.OK
    assert processor.stats()["live_view"] == LiveView.OK

    now[0] += 10  # The phone stopped streaming
    assert processor.live_view() == LiveView.OFFLINE


def test_store_drops_oldest_when_full():
    store = MemoryFrameStore(2)
    metrics = measure(scene())
    for t in range(3):
        store.add(float(t), scene(), metrics, Reason.KEPT_NEW, [])
    assert [f.id for f in store.search(FrameQuery(limit=10))] == [3, 2]
    assert store.get(1) is None

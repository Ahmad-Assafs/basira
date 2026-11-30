import numpy as np
import pytest

from app.config import WEIGHTS_DIR
from app.frames.privacy import (
    CARD_PROMPTS,
    CardFinder,
    FaceBlurrer,
    SensitiveTextBlurrer,
    is_sensitive_document,
    pixelate,
    tiles,
)

MODEL = WEIGHTS_DIR / "face_detection_yunet_2023mar.onnx"


def test_pixelate_changes_only_the_face_and_its_margin():
    rng = np.random.default_rng(0)
    image = rng.integers(0, 255, (200, 200, 3), dtype=np.uint8)

    out = pixelate(image, [(80, 80, 40, 40)])  # Grown by 25%: 70..130

    assert (out[:70] == image[:70]).all() and (out[130:] == image[130:]).all()
    face = out[70:130, 70:130]
    assert len(np.unique(face.reshape(-1, 3), axis=0)) <= 64  # At most 8x8 blocks are left
    assert (image[70:130, 70:130] != face).any()


@pytest.mark.skipif(not MODEL.exists(), reason="face model not downloaded")
def test_yunet_finds_no_face_in_noise():
    image = np.random.default_rng(1).integers(0, 255, (480, 640, 3), dtype=np.uint8)
    assert FaceBlurrer(MODEL)(image)[1] == 0


class Item:
    def __init__(self, text, box):
        self.text, self.box = text, box


class FakeReader:
    def __init__(self, items):
        self.items = items
        self.remembered = None

    def read(self, image):
        return self.items

    def remember(self, image, items):
        self.remembered = (image, items)


def test_a_card_number_split_into_groups_is_sensitive():
    line = [Item(group, (20 + i * 60, 100, 70 + i * 60, 120)) for i, group in enumerate(["4111", "1111", "1111", "1111"])]
    assert is_sensitive_document(line)


@pytest.mark.parametrize("text", ["IDENTITY CARD", "Carte d'identité", "بطاقة هوية", "P<LBNASSAF<<AHMAD<<<<<<", "VALID THRU 08/29"])
def test_card_and_id_words_are_sensitive(text):
    assert is_sensitive_document([Item(text, (0, 0, 100, 20))])


@pytest.mark.parametrize("texts", [["EXIT"], ["Room 1204"], ["Open 9:00 - 18:00"], ["12,500 LBP"], ["خروج"]])
def test_ordinary_signs_are_not_sensitive(texts):
    assert not is_sensitive_document([Item(t, (0, i * 40, 200, i * 40 + 20)) for i, t in enumerate(texts)])


def test_numbers_on_different_lines_are_not_added_up():
    assert not is_sensitive_document([Item("Room 1204", (0, 0, 100, 20)), Item("Floor 12345", (0, 200, 100, 220))])


def test_on_a_card_every_text_line_is_pixelated_names_too():
    image = np.random.default_rng(2).integers(0, 255, (300, 400, 3), dtype=np.uint8)
    name = Item("AHMAD ASSAF", (40, 200, 200, 220))
    number = Item("4111 1111 1111 1111", (40, 150, 300, 170))
    out, hidden = SensitiveTextBlurrer(FakeReader([number, name]))(image)

    assert hidden == 2
    assert (out[195:225, 40:200] != image[195:225, 40:200]).any()  # The name is changed
    assert (out[:100] == image[:100]).all()  # Above the card is untouched


class FakeClip:
    """Card prompts match tiles whose pixels are 255 (the "card"); everything else matches "a room"."""

    def embed_text(self, text):
        return np.array([1.0, 0.0]) if any(p in text for p in CARD_PROMPTS) else np.array([0.0, 1.0])

    def embed_images(self, images):
        return np.array([[1.0, 0.0] if (image == 255).mean() > 0.5 else [0.0, 1.0] for image in images])


def test_a_card_ocr_cannot_read_is_found_by_its_look_and_pixelated():
    image = np.random.default_rng(3).integers(0, 200, (600, 400, 3), dtype=np.uint8)
    image[220:400, 0:200] = 255  # The "card" fills 90% of the tile at x 0-200, y 200-400
    out, hidden = SensitiveTextBlurrer(FakeReader([]), CardFinder(lambda: FakeClip()))(image)

    assert hidden == 1
    assert (out[200:220, 0:200] != image[200:220, 0:200]).any()  # The tile is pixelated
    assert (out[:200] == image[:200]).all() and (out[400:] == image[400:]).all()  # The rest is untouched


def test_no_card_check_while_clip_is_loading():
    image = np.full((600, 400, 3), 255, np.uint8)
    assert CardFinder(lambda: None)(image) == []


def test_tiles_overlap_and_cover_the_frame():
    boxes = tiles(1280, 720)
    assert len(boxes) == 15 and boxes[0] == (0, 0, 360, 426) and boxes[-1] == (360, 852, 360, 426)


def test_a_frame_without_a_card_is_left_alone():
    image = np.zeros((100, 100, 3), np.uint8)
    out, hidden = SensitiveTextBlurrer(FakeReader([Item("EXIT", (10, 10, 50, 30))]))(image)
    assert hidden == 0 and out is image


def test_text_read_before_storing_is_handed_on_without_what_was_hidden():
    image = np.random.default_rng(4).integers(0, 200, (600, 400, 3), dtype=np.uint8)
    image[220:400, 0:200] = 255  # A card in the tile x 0-200, y 200-400
    on_card, sign = Item("4111", (20, 300, 80, 320)), Item("EXIT", (250, 20, 350, 60))
    reader = FakeReader([on_card, sign])
    found = []
    out, _ = SensitiveTextBlurrer(reader, CardFinder(lambda: FakeClip()), on_found=lambda: found.append(1))(image)

    assert reader.remembered[0] is out and reader.remembered[1] == [sign]  # The analyzer reuses it, minus the card
    assert found == [1]  # The user is told


def test_nothing_found_tells_no_one():
    found = []
    SensitiveTextBlurrer(FakeReader([Item("EXIT", (0, 0, 50, 20))]), on_found=lambda: found.append(1))(np.zeros((90, 90, 3), np.uint8))
    assert found == []


def test_the_ocr_reader_reuses_text_remembered_for_the_same_image():
    from app.vision.ocr import TextReader

    reader = TextReader()  # Not loaded: a real read would load EasyOCR
    image = np.zeros((10, 10, 3), np.uint8)
    reader.remember(image, ["text"])
    assert reader.read(image) == ["text"]

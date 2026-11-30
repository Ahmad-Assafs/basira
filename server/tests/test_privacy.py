import numpy as np
import pytest

from app.config import WEIGHTS_DIR
from app.frames.privacy import FaceBlurrer, SensitiveTextBlurrer, is_sensitive_document, pixelate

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

    def read(self, image):
        return self.items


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


def test_a_frame_without_a_card_is_left_alone():
    image = np.zeros((100, 100, 3), np.uint8)
    out, hidden = SensitiveTextBlurrer(FakeReader([Item("EXIT", (10, 10, 50, 30))]))(image)
    assert hidden == 0 and out is image

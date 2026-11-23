import numpy as np
import pytest

from app.config import WEIGHTS_DIR
from app.frames.privacy import FaceBlurrer, pixelate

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

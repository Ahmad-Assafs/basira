from app.frames.quality import hamming, measure
from tests.images import blank, blurred, darkened, scene, with_noise


def test_blurred_frame_is_less_sharp():
    assert measure(scene()).sharpness > 5 * measure(blurred(scene())).sharpness


def test_metrics_do_not_depend_on_resolution():
    full = measure(scene(width=1280, height=720))
    small = measure(scene(width=1280, height=720)[::2, ::2])
    assert abs(full.brightness - small.brightness) < 2


def test_blank_frame_has_no_edges():
    assert measure(blank()).edge_density == 0
    assert measure(scene()).edge_density > 0.01


def test_dark_frame_has_low_brightness():
    assert measure(darkened(scene(), 0.2)).brightness < measure(scene()).brightness / 3


def test_hash_matches_same_scene_despite_noise():
    assert hamming(measure(scene()).dhash, measure(with_noise(scene())).dhash) < 10


def test_hash_differs_between_scenes():
    assert hamming(measure(scene(1)).dhash, measure(scene(2)).dhash) >= 10

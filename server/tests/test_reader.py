from app.stream.reader import StreamReader
from tests.fakes import FakeCapture, FakeCaptureFactory, wait_until


def make_reader(*captures: FakeCapture) -> tuple[StreamReader, FakeCaptureFactory]:
    factory = FakeCaptureFactory(*captures)
    return StreamReader("rtsp://test/live", capture_factory=factory, reconnect_delay=0.01), factory


def test_no_frame_before_start():
    reader, _ = make_reader(FakeCapture(5))
    assert reader.latest() is None
    status = reader.status()
    assert not status.connected
    assert status.frames_received == 0


def test_reads_frames_and_reports_size():
    reader, _ = make_reader(FakeCapture(1000, width=640, height=480))
    reader.start()
    try:
        assert wait_until(lambda: reader.status().frames_received >= 10)
        status = reader.status()
        assert status.connected
        assert (status.width, status.height) == (640, 480)
        assert status.fps > 0
        assert reader.latest().index == status.frames_received - 1
    finally:
        reader.stop()


def test_keeps_retrying_until_stream_appears():
    reader, factory = make_reader(FakeCapture(0, opened=False), FakeCapture(0, opened=False), FakeCapture(1000))
    reader.start()
    try:
        assert wait_until(lambda: reader.status().connected)
        assert factory.calls == 3
        assert reader.status().reconnects == 2
        assert reader.status().error is None
    finally:
        reader.stop()


def test_reconnects_after_stream_drops():
    reader, _ = make_reader(FakeCapture(5), FakeCapture(1000))
    reader.start()
    try:
        assert wait_until(lambda: reader.status().frames_received > 5)
        assert reader.status().reconnects == 1
    finally:
        reader.stop()


def test_reports_error_while_disconnected():
    reader, _ = make_reader(FakeCapture(0, opened=False))
    reader.start()
    try:
        assert wait_until(lambda: reader.status().error is not None)
        assert not reader.status().connected
        assert reader.status().fps == 0
    finally:
        reader.stop()


def test_stop_releases_capture():
    reader, factory = make_reader(FakeCapture(1_000_000))
    reader.start()
    assert wait_until(lambda: reader.status().connected)
    reader.stop()
    assert factory.created[0].released

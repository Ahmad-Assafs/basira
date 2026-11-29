from fastapi.testclient import TestClient

from app.db.memory import MemoryFrameStore
from app.main import create_app
from app.stream.reader import StreamReader
from tests.fakes import FakeCaptureFactory


class FakeVoice:
    def __init__(self, fail=False):
        self.fail = fail
        self.said = []
        self.ready = False

    def load(self):
        pass

    def wav(self, text, language):
        if self.fail:
            raise RuntimeError("model missing")
        self.said.append((text, language))
        return b"RIFF....WAVE"


def client(voice):
    reader = StreamReader("rtsp://test", capture_factory=FakeCaptureFactory([]))
    return TestClient(create_app(reader, analyzer=None, store=MemoryFrameStore(5), voice=voice))


def test_speech_returns_wav_in_the_asked_language():
    voice = FakeVoice()
    response = client(voice).get("/ask/speech", params={"text": "Attention : une chaise.", "lang": "fr"})
    assert response.status_code == 200 and response.headers["content-type"] == "audio/wav"
    assert voice.said == [("Attention : une chaise.", "fr")]


def test_speech_rejects_other_languages_and_empty_text():
    c = client(FakeVoice())
    assert c.get("/ask/speech", params={"text": "Olá", "lang": "pt"}).status_code == 422
    assert c.get("/ask/speech", params={"text": "", "lang": "en"}).status_code == 422


def test_status_says_whether_the_server_voice_is_ready():
    assert client(FakeVoice()).get("/ask/status").json()["voice_ready"] is False  # Not loaded yet
    assert client(None).get("/ask/status").json()["voice_ready"] is False


def test_speech_says_503_when_the_phone_should_use_its_own_voice():
    assert client(FakeVoice(fail=True)).get("/ask/speech", params={"text": "Hi"}).status_code == 503
    assert client(None).get("/ask/speech", params={"text": "Hi"}).status_code == 503

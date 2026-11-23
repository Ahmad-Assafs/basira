from types import SimpleNamespace

from app.assistant import speech
from app.assistant.speech import SpeechToText


class FakeWhisper:
    """Hears Portuguese unless told the language, like Whisper did with a French question."""

    def __init__(self):
        self.calls = []

    def transcribe(self, samples, language=None, **_):
        self.calls.append(language)
        info = SimpleNamespace(
            language=language or "pt", duration=2.0, all_language_probs=[("pt", 0.6), ("fr", 0.3), ("en", 0.05)]
        )
        return iter([SimpleNamespace(text=f"heard as {info.language}")]), info


def test_other_languages_are_redone_in_the_likeliest_supported_one(monkeypatch):
    monkeypatch.setattr(speech, "decode_audio", lambda audio: b"")
    stt = SpeechToText()
    stt._model = FakeWhisper()

    transcript = stt.transcribe(b"audio")

    assert stt._model.calls == [None, "fr"]
    assert (transcript.language, transcript.text) == ("fr", "heard as fr")

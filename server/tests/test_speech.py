from types import SimpleNamespace

import pytest

from app.assistant import speech
from app.assistant.speech import SpeechToText, script_matches


class FakeWhisper:
    """Auto-detects `detected` with `probability`; forced into a language, says what `heard` gives for it."""

    def __init__(self, detected, probability, probs, heard):
        self.detected, self.probability, self.probs, self.heard = detected, probability, probs, heard
        self.calls = []

    def transcribe(self, samples, language=None, **_):
        self.calls.append(language)
        code = language or self.detected
        text, logprob = self.heard[code]
        info = SimpleNamespace(language=code, language_probability=self.probability, duration=2.0, all_language_probs=self.probs)
        return iter([SimpleNamespace(text=text, avg_logprob=logprob)]), info


@pytest.fixture
def stt(monkeypatch):
    monkeypatch.setattr(speech, "decode_audio", lambda audio: b"")
    return SpeechToText()


def test_other_languages_are_redone_in_the_likeliest_supported_ones(stt):
    stt._model = FakeWhisper("pt", 0.6, [("pt", 0.6), ("fr", 0.3), ("en", 0.05)],
                             {"pt": ("Queres que", -0.3), "fr": ("Qu'est-ce que", -0.4), "en": ("Cares key", -1.2)})

    transcript = stt.transcribe(b"audio")

    assert stt._model.calls == [None, "fr", "en"]
    assert (transcript.language, transcript.text) == ("fr", "Qu'est-ce que")


def test_english_heard_as_arabic_is_answered_in_english(stt):
    # What happened on the phone: an English question came back as "هل can I walk through the door"
    stt._model = FakeWhisper("ar", 0.95, [("ar", 0.95), ("en", 0.04), ("fr", 0.01)],
                             {"ar": ("هل can I walk through the door", -0.5), "en": ("Can I walk through the door?", -0.2)})

    transcript = stt.transcribe(b"audio")

    assert (transcript.language, transcript.text) == ("en", "Can I walk through the door?")


def test_unsure_language_keeps_the_most_likely_transcript(stt):
    stt._model = FakeWhisper("ar", 0.6, [("ar", 0.6), ("en", 0.35)],
                             {"ar": ("هل يمكنني أن أمتع", -0.9), "en": ("Can I walk through the door?", -0.25)})

    assert stt.transcribe(b"audio").language == "en"


def test_a_confident_arabic_question_is_transcribed_once(stt):
    stt._model = FakeWhisper("ar", 0.98, [("ar", 0.98)], {"ar": ("هل تتكلم اللغة العربية؟", -0.2)})

    transcript = stt.transcribe(b"audio")

    assert stt._model.calls == [None]
    assert transcript.language == "ar"


def test_script_matches():
    assert script_matches("هل تتكلم العربية؟", "ar")
    assert not script_matches("هل can I walk through the door", "ar")
    assert script_matches("Qu'est-ce que c'est ?", "fr")
    assert not script_matches("مرحبا", "en")

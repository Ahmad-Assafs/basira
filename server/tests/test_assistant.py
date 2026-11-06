import time

import pytest
from fastapi.testclient import TestClient

from app.assistant.assistant import Assistant
from app.assistant.llm import DraftAnswer, SearchPlan, describe_age, encode_image
from app.assistant.safety import (
    CAMERA_OFF,
    CAUTION,
    TOO_DARK,
    NOT_SURE,
    NOTHING_SEEN,
    SERVICE_DOWN,
    apply_rules,
    ensure_uncertainty,
    remove_safety_claims,
)
from app.db.memory import MemoryFrameStore
from app.main import create_app
from app.stream.reader import StreamReader
from app.vision.results import FrameAnalysis
from tests.fakes import FakeCaptureFactory, FakeEmbedder, FakeModel, FakeSpeech
from tests.test_db import CHAIR, EXIT, EXIT_AR, PERSON, add_colored, fill


def plan(**overrides) -> SearchPlan:
    fields = dict(language="en", scene_query="a scene", text_query=None, object_label=None, minutes_ago=None, about_now=False)
    return SearchPlan(**(fields | overrides))


# ---------- safety rules ----------


@pytest.mark.parametrize(
    "language, answer",
    [
        ("en", "There is a crossing ahead. It is safe to cross now."),
        ("en", "The path looks clear. You can walk safely."),
        ("fr", "Il y a un passage piéton. Vous pouvez traverser, c'est sans danger."),
        ("fr", "La route est sûre."),
        ("ar", "يوجد ممر مشاة أمامك. يمكنك العبور بأمان."),
        ("ar", "الطريق آمن."),
    ],
)
def test_safety_claims_are_removed(language, answer):
    result, changed = remove_safety_claims(answer, language)
    assert changed
    assert result.endswith(CAUTION[language])
    assert "safe" not in result.lower() and "بأمان" not in result and "sans danger" not in result


def test_sentences_without_safety_claims_are_kept():
    result, changed = remove_safety_claims("There is a crossing ahead. It is safe to cross now.", "en")
    assert result.startswith("There is a crossing ahead.")
    assert remove_safety_claims("A chair is on your left.", "en") == ("A chair is on your left.", False)


def test_english_safety_claim_inside_other_language_is_caught():
    result, changed = remove_safety_claims("Il y a une porte. It is safe.", "fr")
    assert changed and "safe" not in result


def test_warnings_and_french_not_sure_are_allowed():
    assert not remove_safety_claims("Careful, this looks unsafe.", "en")[1]
    assert not remove_safety_claims("Je ne suis pas sûr de ce que c'est.", "fr")[1]


def test_low_confidence_starts_with_not_sure():
    assert ensure_uncertainty("It might be a cup.", "en", confident=False) == "I'm not sure. It might be a cup."
    assert ensure_uncertainty("C'est peut-être une tasse.", "fr", confident=False).startswith(NOT_SURE["fr"])
    assert ensure_uncertainty("ربما كوب.", "ar", confident=False).startswith(NOT_SURE["ar"])
    assert ensure_uncertainty("I'm not sure, maybe a cup.", "en", confident=False) == "I'm not sure, maybe a cup."
    assert ensure_uncertainty("It is a cup.", "en", confident=True) == "It is a cup."


def test_apply_rules_reports_what_changed():
    answer, rules = apply_rules("It is safe to cross.", "en", confident=False)
    assert rules == ["no_safety_claims", "not_sure"]
    assert answer == f"{NOT_SURE['en']} {CAUTION['en']}"


# ---------- retrieval and answering ----------


def setup(model=None, speech=None, embedder=None, now=None, live="ok"):
    store = MemoryFrameStore(20)
    now = now or time.time()
    assistant = Assistant(
        store, model or FakeModel(), speech, embedder=lambda: embedder, clock=lambda: now, live_view=lambda: live
    )
    return store, assistant, now


@pytest.mark.parametrize("live, message, rule", [("dark", TOO_DARK, "too_dark"), ("offline", CAMERA_OFF, "camera_off")])
def test_question_about_now_with_unusable_camera_does_not_describe_old_frames(live, message, rule):
    model = FakeModel(plan=plan(language="ar", about_now=True))
    store, assistant, now = setup(model, live=live)
    fill(store, [(now - 120, [], [CHAIR])])  # From before the room went dark
    record = assistant.ask("ماذا يوجد أمامي؟")
    assert record.answer == message["ar"] and record.confidence == "low"
    assert record.rules_applied == (rule,) and record.frame_ids == ()
    assert model.evidence is None  # The old frames were never described


def test_question_about_the_past_still_works_in_the_dark():
    model = FakeModel(plan=plan(object_label="chair"))
    store, assistant, now = setup(model, live="dark")
    (chair,) = fill(store, [(now - 120, [], [CHAIR])])
    assistant.ask("Where did I see a chair?")
    assert [e.frame_id for e in model.evidence] == [chair]


def test_question_about_now_uses_newest_frames():
    model = FakeModel(plan=plan(about_now=True))
    store, assistant, now = setup(model)
    old, mid, new = fill(store, [(now - 600, [EXIT], []), (now - 30, [], [CHAIR]), (now - 2, [], [PERSON])])
    record = assistant.ask("What is in front of me?")
    assert [e.frame_id for e in model.evidence] == [new, mid]
    assert model.evidence[0].matched_by == ["now"]
    assert model.evidence[0].objects == ["person (center, medium)"]
    assert record.answer == "There is a door ahead." and record.id == 1
    assert set(record.timings) >= {"plan_ms", "retrieve_ms", "answer_ms", "total_ms"}


def test_text_matches_come_first_and_respect_the_time_window():
    model = FakeModel(plan=plan(text_query="مخرج", minutes_ago=5, about_now=True))
    store, assistant, now = setup(model)
    old_exit, new_exit, latest = fill(
        store, [(now - 900, [EXIT_AR], []), (now - 120, [EXIT_AR], []), (now - 1, [], [PERSON])]
    )
    assistant.ask("وين المخرج؟")
    ids = [e.frame_id for e in model.evidence]
    assert ids[0] == new_exit and "text" in model.evidence[0].matched_by
    assert old_exit not in ids  # Outside the 5-minute window
    assert latest in ids
    assert model.evidence[0].texts == ["مخرج الطوارئ"]


def test_meaning_matches_need_enough_similarity():
    embedder = FakeEmbedder()
    model = FakeModel(plan=plan(scene_query="red"))
    store, assistant, now = setup(model, embedder=embedder)
    red, blue = add_colored(store, embedder, [("red", now - 60), ("blue", now - 30)])
    assistant.ask("Where was the red thing?")
    assert [e.frame_id for e in model.evidence] == [red]  # Blue is only 0.18 similar: left out
    assert model.evidence[0].matched_by == ["meaning"]


def test_frames_are_capped_and_merged():
    model = FakeModel(plan=plan(object_label="person", about_now=True))
    store, assistant, now = setup(model)
    ids = fill(store, [(now - i, [], [PERSON]) for i in range(10, 0, -1)])
    assistant.ask("Is anyone here?")
    newest = ids[-1]
    assert len(model.evidence) <= assistant.max_frames
    assert model.evidence[0].frame_id == newest and model.evidence[0].matched_by == ["now", "object"]


def test_no_frames_means_not_sure_without_calling_the_model():
    model = FakeModel(plan=plan(language="fr", about_now=True))
    store, assistant, now = setup(model)
    record = assistant.ask("Qu'y a-t-il devant moi ?")
    assert record.answer == NOTHING_SEEN["fr"] and record.confidence == "low"
    assert model.evidence is None


def test_model_safety_claim_is_rewritten_and_recorded():
    answer = DraftAnswer(answer="The crossing light is green. It is safe to cross.", confidence="high", used_frame_ids=[1])
    store, assistant, now = setup(FakeModel(answer=answer))
    fill(store, [(now - 1, [], [])])
    record = assistant.ask("Can I cross?")
    assert record.answer == f"The crossing light is green. {CAUTION['en']}"
    assert record.rules_applied == ("no_safety_claims",)
    assert record.frame_ids == (1,)


def test_low_confidence_answer_says_not_sure():
    answer = DraftAnswer(answer="It may be a bottle.", confidence="low", used_frame_ids=[])
    store, assistant, now = setup(FakeModel(answer=answer))
    fill(store, [(now - 1, [], [])])
    record = assistant.ask("What am I holding?")
    assert record.answer == "I'm not sure. It may be a bottle."
    assert record.frame_ids == (1,)  # No ids from the model: fall back to the frames shown


def test_refusal_becomes_not_sure():
    store, assistant, now = setup(FakeModel(refuse=True))
    fill(store, [(now - 1, [], [])])
    record = assistant.ask("What is this?")
    assert record.answer == NOT_SURE["en"] and record.confidence == "low"


def test_answer_failure_retries_with_the_best_frame():
    model = FakeModel(plan=plan(about_now=True), fail_answers=1)
    store, assistant, now = setup(model)
    fill(store, [(now - 2, [], []), (now - 1, [], [])])
    record = assistant.ask("What is in front of me?")
    assert model.answer_calls == [2, 1]  # First with both frames, then only the best one
    assert record.answer == "There is a door ahead." and "service_error" not in record.rules_applied


def test_answer_service_down_gives_a_spoken_not_sure():
    model = FakeModel(plan=plan(language="ar", about_now=True), fail_answers=5)
    store, assistant, now = setup(model)
    fill(store, [(now - 2, [], []), (now - 1, [], [])])
    record = assistant.ask("ماذا يوجد أمامي؟")
    assert record.answer == SERVICE_DOWN["ar"] and record.confidence == "low"
    assert record.rules_applied == ("service_error",)
    assert len(model.answer_calls) == 2


def test_planner_failure_falls_back_to_newest_frames():
    model = FakeModel(fail_plan=True)
    store, assistant, now = setup(model)
    (frame_id,) = fill(store, [(now - 1, [], [])])
    record = assistant.ask("What is in front of me?")
    assert [e.frame_id for e in model.evidence] == [frame_id]
    assert record.plan["about_now"] is True


def test_voice_question_uses_the_language_whisper_heard():
    model = FakeModel(plan=plan(language="en", about_now=True))
    speech = FakeSpeech("ماذا يوجد أمامي", "ar")
    store, assistant, now = setup(model, speech=speech)
    fill(store, [(now - 1, [], [])])
    record = assistant.ask_voice(b"audio-bytes")
    assert speech.audio == b"audio-bytes"
    assert model.language == "ar" and record.language == "ar"
    assert record.source == "voice" and "stt_ms" in record.timings
    assert record.timings["total_ms"] >= record.timings["stt_ms"]
    assert record.question == "ماذا يوجد أمامي"


def test_nothing_heard_is_not_sure():
    store, assistant, now = setup(speech=FakeSpeech("", "fr"))
    record = assistant.ask_voice(b"silence")
    assert record.answer == NOT_SURE["fr"]


def test_helpers():
    assert describe_age(3) == "just now"
    assert describe_age(45) == "45 seconds ago"
    assert describe_age(300) == "5 minutes ago"
    import base64

    import numpy as np

    data = base64.b64decode(encode_image(np.zeros((1440, 2560, 3), np.uint8)))
    assert data[:2] == b"\xff\xd8"  # JPEG


def test_gemini_model_builds_request_and_handles_blocks():
    from types import SimpleNamespace

    import numpy as np

    from app.assistant.llm import Evidence, GeminiModel, ModelRefused

    calls = []

    def generate_content(model, contents, config):
        calls.append((model, contents, config))
        parsed = None if "blocked" in str(contents[-1]) else DraftAnswer(answer="A cup.", confidence="high", used_frame_ids=[3])
        return SimpleNamespace(parsed=parsed, candidates=[SimpleNamespace(finish_reason="SAFETY")])

    gemini = GeminiModel("key", "gemini-test")
    gemini._client = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
    evidence = [Evidence(3, np.zeros((720, 1280, 3), np.uint8), 5.0, ["EXIT"], ["cup (center, small)"], ["now"])]
    assert gemini.answer("What is this?", "fr", evidence).answer == "A cup."
    model, contents, config = calls[0]
    assert model == "gemini-test" and contents[0].startswith("Frame 3, taken just now.") and "EXIT" in contents[0]
    assert contents[1].inline_data.mime_type == "image/jpeg" and contents[-1] == "Question: What is this?"
    assert "(fr)" in config.system_instruction and config.response_mime_type == "application/json"
    with pytest.raises(ModelRefused):
        gemini.answer("blocked", "en", evidence)
    assert GeminiModel("").configured is False


# ---------- API ----------


def client_with_assistant(model=None, speech=None):
    store = MemoryFrameStore(20)
    reader = StreamReader("rtsp://test/live", capture_factory=FakeCaptureFactory(), reconnect_delay=0.01)
    assistant = Assistant(store, model or FakeModel(), speech or FakeSpeech())
    return TestClient(create_app(reader, analyzer=None, store=store, assistant=assistant)), store


def test_ask_endpoints_and_history():
    client, store = client_with_assistant()
    with client:
        frame = store.add(time.time(), *_frame_parts())
        store.set_analysis(frame.id, FrameAnalysis((EXIT,), (), 1.0, 1.0))
        text = client.post("/ask", json={"question": "What is in front of me?"}).json()
        assert text["answer"] == "There is a door ahead." and text["frames"][0]["image_url"] == f"/frames/{frame.id}.jpg"
        voice = client.post("/ask/voice", content=b"fake-webm", headers={"Content-Type": "audio/webm"}).json()
        assert voice["source"] == "voice"
        history = client.get("/ask/history").json()
        assert [h["id"] for h in history] == [voice["id"], text["id"]]
        assert client.post("/ask/voice", content=b"").status_code == 400
        assert client.post("/ask", json={"question": ""}).status_code == 422
        assert client.get("/ask/status").json()["configured"] is True
        page = client.get("/ask/test").text
        assert "Basira" in page and "/static/basira.css" in page
        logo = client.get("/static/logo-mark.svg")
        assert logo.status_code == 200 and logo.headers["content-type"].startswith("image/svg")
        assert "--accent: #FFC23D" in client.get("/static/basira.css").text


def test_ask_without_api_key_explains_what_to_do():
    client, _ = client_with_assistant(model=FakeModel(configured=False))
    with client:
        response = client.post("/ask", json={"question": "hello"})
        assert response.status_code == 503 and "GEMINI_API_KEY" in response.json()["detail"]


def _frame_parts():
    from app.frames.quality import measure
    from app.frames.selector import Reason
    from tests.images import scene

    return scene(), measure(scene()), Reason.KEPT_NEW, []

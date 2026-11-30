import os

# app.main builds a module-level app on import; keep it from loading the real
# OCR/YOLO models or connecting to the real database. Tests pass their own
# fake analyzer and store to create_app(); database tests use basira_test.
os.environ.setdefault("VISION_ENABLED", "false")
os.environ.setdefault("ASSISTANT_ENABLED", "false")
os.environ.setdefault("BLUR_FACES", "false")  # The face model is tested in test_privacy.py
os.environ.setdefault("BLUR_SENSITIVE", "false")  # Needs OCR; tested in test_privacy.py with a fake reader
os.environ["DATABASE_URL"] = ""
os.environ.setdefault("SERVER_VOICE", "false")  # The voice model is ~400 MB; tests use a fake

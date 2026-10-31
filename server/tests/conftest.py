import os

# app.main builds a module-level app on import; keep it from loading the real
# OCR/YOLO models. Tests pass their own fake analyzer to create_app().
os.environ.setdefault("VISION_ENABLED", "false")

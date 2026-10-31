from app.config import WEIGHTS_DIR, Settings
from app.vision.analyzer import AnalysisStore, FrameAnalyzer
from app.vision.objects import ObjectDetector
from app.vision.ocr import TextReader


def resolve_device(setting: str) -> str:
    if setting != "auto":
        return setting
    import torch

    return "cuda:0" if torch.cuda.is_available() else "cpu"


def build_analyzer(store: AnalysisStore, settings: Settings) -> FrameAnalyzer:
    device = resolve_device(settings.vision_device)
    text_reader = TextReader(
        languages=settings.ocr_languages,
        use_gpu=device.startswith("cuda"),
        model_dir=WEIGHTS_DIR / "easyocr",
        min_confidence=settings.ocr_min_confidence,
    )
    detector = ObjectDetector(
        WEIGHTS_DIR / settings.yolo_model, device=device, min_confidence=settings.object_min_confidence
    )
    return FrameAnalyzer(store, text_reader, detector, device=device)

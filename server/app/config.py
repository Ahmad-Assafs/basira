from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]
# Downloaded model weights (git-ignored)
WEIGHTS_DIR = REPO_ROOT / "server" / "weights"


class Settings(BaseSettings):
    """Server settings, read from environment variables or the repo-root .env file."""

    model_config = SettingsConfigDict(env_file=REPO_ROOT / ".env", extra="ignore")

    rtsp_url: str = "rtsp://localhost:8554/live"
    # Seconds to wait before reconnecting after the stream drops
    stream_reconnect_delay: float = 2.0
    # How many frames per second are checked for keeping (the stream itself runs at ~30)
    frame_sample_fps: float = 5.0
    # Kept frames held in memory until the database is added
    frame_buffer_size: int = 300

    # OCR and object detection on kept frames
    vision_enabled: bool = True
    # "auto" uses the NVIDIA GPU if PyTorch can see one, otherwise the CPU
    vision_device: str = "auto"
    ocr_languages: list[str] = ["ar", "en"]
    ocr_min_confidence: float = 0.3
    yolo_model: str = "yolo11n.pt"
    object_min_confidence: float = 0.35
    # Origins allowed to call the API from a browser (the dashboard dev server)
    cors_origins: list[str] = ["http://localhost:5173"]


settings = Settings()

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]
# Downloaded model weights (git-ignored)
WEIGHTS_DIR = REPO_ROOT / "server" / "weights"
# Stored frame images (git-ignored)
STORAGE_DIR = REPO_ROOT / "server" / "storage"


class Settings(BaseSettings):
    """Server settings, read from environment variables or the repo-root .env file."""

    model_config = SettingsConfigDict(env_file=REPO_ROOT / ".env", extra="ignore")

    rtsp_url: str = "rtsp://localhost:8554/live"
    # Seconds to wait before reconnecting after the stream drops
    stream_reconnect_delay: float = 2.0
    # How many frames per second are checked for keeping (the stream itself runs at ~30)
    frame_sample_fps: float = 2.0
    # PostgreSQL connection. Empty: keep frames in memory only (lost on restart)
    database_url: str = ""
    # Frames held when running without a database
    frame_buffer_size: int = 300
    # Stored frames older than this are deleted, with their images (0 keeps them forever)
    frame_retention_minutes: float = 30
    retention_check_seconds: float = 60

    # Pixelate every face before a frame is stored (privacy: no identifiable faces are kept)
    blur_faces: bool = True
    # Pixelate the text of bank cards and IDs before a frame is stored (needs OCR: VISION_ENABLED)
    blur_sensitive: bool = True
    # Camera field of view along the long side of the frame, for obstacle distances (typical phone: ~66)
    camera_fov_degrees: float = 66.0

    # OCR and object detection on kept frames
    vision_enabled: bool = True
    # "auto" uses the NVIDIA GPU if PyTorch can see one, otherwise the CPU
    vision_device: str = "auto"
    ocr_languages: list[str] = ["ar", "en"]
    ocr_min_confidence: float = 0.3
    yolo_model: str = "yolo11n.pt"
    object_min_confidence: float = 0.35
    # CLIP embeddings for search by meaning (open_clip model name and pretrained tag)
    clip_enabled: bool = True
    clip_model: str = "MobileCLIP2-S2"
    clip_pretrained: str = "dfndr2b"
    # Voice Q&A: a vision-language model answers from the retrieved frames
    assistant_enabled: bool = True
    vlm_provider: str = "gemini"  # gemini (free tier) or claude
    gemini_api_key: str = ""  # From https://aistudio.google.com/apikey
    # Lite: ~2 s per call on the free tier; the bigger Flash models timed out there
    gemini_model: str = "gemini-flash-lite-latest"
    vlm_api_key: str = ""  # Claude API key (or set ANTHROPIC_API_KEY)
    vlm_model: str = "claude-haiku-5-5"
    vlm_effort: str = "low"  # Claude only: low, medium, high (more thinking is slower)
    assistant_max_frames: int = 4  # Frames shown to the model per question
    # Speech to text (faster-whisper): tiny, base, small, medium, large-v3-turbo
    whisper_model: str = "small"
    whisper_device: str = "auto"
    # Answers spoken by Supertonic 3 on the server (same voice on every phone); off: the phone's own voices
    server_voice: bool = True
    voice_name: str = "F1"  # M1-M5 or F1-F5
    # Origins allowed to call the API from a browser (the dashboard dev server)
    cors_origins: list[str] = ["http://localhost:5173"]


settings = Settings()

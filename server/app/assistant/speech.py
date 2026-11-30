"""Speech to text with faster-whisper: the recorded question becomes text, and its language is detected."""

import io
import logging
import os
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

SAMPLE_RATE = 16000
LANGUAGES = ("en", "fr", "ar")
SURE = 0.9  # Below this language probability, the clip is checked in the two likeliest languages


@dataclass(frozen=True)
class Transcript:
    text: str
    language: str  # Whisper's language code, e.g. "en", "fr", "ar"
    audio_seconds: float


class SpeechToText:
    """Loads the Whisper model on first use. GPU if CTranslate2 can use it, otherwise CPU."""

    def __init__(self, model_size: str = "small", device: str = "auto", model_dir: Path | None = None) -> None:
        self.model_size = model_size
        self.requested_device = device
        self.model_dir = model_dir
        self.device: str | None = None
        self._model = None
        self._lock = threading.Lock()

    @property
    def ready(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        with self._lock:
            if self._model is not None:
                return
            add_cuda12_libraries()
            from faster_whisper import WhisperModel

            root = str(self.model_dir) if self.model_dir else None
            attempts = [("cuda", "float16"), ("cpu", "int8")] if self.requested_device in ("auto", "cuda") else [("cpu", "int8")]
            last_error = None
            for device, compute_type in attempts:
                try:
                    model = WhisperModel(self.model_size, device=device, compute_type=compute_type, download_root=root)
                    # Loading can succeed on the GPU and still fail on first use (CTranslate2 needs the CUDA 12
                    # cuBLAS/cuDNN libraries), so run one second of silence through it before trusting it
                    segments, _ = model.transcribe(np.zeros(SAMPLE_RATE, np.float32), language="en")
                    list(segments)
                    self._model = model
                    self.device = device
                    log.info("Whisper ready: %s on %s (%s)", self.model_size, device, compute_type)
                    return
                except Exception as exc:  # e.g. CUDA libraries missing: fall back to the CPU
                    log.warning("Whisper could not start on %s: %s", device, exc)
                    last_error = exc
            raise RuntimeError(f"could not load Whisper: {last_error}")

    def transcribe(self, audio: bytes) -> Transcript:
        """Any format FFmpeg reads (webm/opus from browsers, m4a/aac from phones, wav, mp3)."""
        self.load()
        samples = decode_audio(audio)
        segments, info = self._model.transcribe(samples, beam_size=5, vad_filter=True)
        text = " ".join(segment.text.strip() for segment in segments).strip()
        if info.language in LANGUAGES and info.language_probability >= SURE and script_matches(text, info.language):
            return Transcript(text, info.language, round(info.duration, 2))
        # Unsure: an English question in an Arabic accent came out as Arabic ("هل can I walk through the door"),
        # French as Portuguese. Redo it in the two likeliest of Basira's languages and keep the one Whisper is surest of
        probs = dict(info.all_language_probs or [])
        candidates = sorted(LANGUAGES, key=lambda code: -probs.get(code, 0.0))[:2]
        log.info("Language unsure (%s %.2f): trying %s", info.language, info.language_probability, candidates)
        score, text, language = max(self._transcribe_in(samples, code) for code in candidates)
        return Transcript(text, language, round(info.duration, 2))

    def _transcribe_in(self, samples: np.ndarray, language: str) -> tuple[float, str, str]:
        """(mean log-probability, text, language) of the clip transcribed in that language."""
        segments = list(self._model.transcribe(samples, language=language, beam_size=5, vad_filter=True)[0])
        text = " ".join(segment.text.strip() for segment in segments).strip()
        if not segments or not script_matches(text, language):
            return float("-inf"), text, language
        return sum(segment.avg_logprob for segment in segments) / len(segments), text, language


def script_matches(text: str, language: str) -> bool:
    """Arabic answers are written in Arabic letters, English and French in Latin ones."""
    arabic = sum("؀" <= ch <= "ۿ" for ch in text)
    latin = sum(ch.isascii() and ch.isalpha() for ch in text)
    return arabic >= latin if language == "ar" else latin >= arabic


def add_cuda12_libraries() -> list[str]:
    """CTranslate2 (under faster-whisper) is built for CUDA 12, while PyTorch here brings CUDA 13. NVIDIA's
    `nvidia-cublas-cu12` / `nvidia-cudnn-cu12` pip packages provide the CUDA 12 DLLs in site-packages, which
    Windows doesn't search: put their folders on the DLL path. Returns the folders added."""
    import importlib.util

    added = []
    for package in ("nvidia.cublas", "nvidia.cudnn"):
        try:
            spec = importlib.util.find_spec(package)
        except ModuleNotFoundError:
            continue
        for location in (spec.submodule_search_locations or []) if spec else []:
            bin_dir = Path(location) / "bin"
            if bin_dir.is_dir() and str(bin_dir) not in os.environ.get("PATH", ""):
                os.add_dll_directory(str(bin_dir))
                os.environ["PATH"] = f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}"
                added.append(str(bin_dir))
    return added


def decode_audio(audio: bytes, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Decodes to 16 kHz mono float32, what Whisper expects. Done here rather than by faster-whisper,
    whose own decoder passes an argument that PyAV 17+ no longer accepts."""
    import av

    resampler = av.AudioResampler(format="s16", layout="mono", rate=sample_rate)
    chunks = []
    with av.open(io.BytesIO(audio), mode="r") as container:
        for frame in container.decode(audio=0):
            chunks.extend(resampled.to_ndarray().ravel() for resampled in resampler.resample(frame))
        chunks.extend(resampled.to_ndarray().ravel() for resampled in resampler.resample(None))  # Flush
    if not chunks:
        return np.zeros(0, np.float32)
    return np.concatenate(chunks).astype(np.float32) / 32768.0

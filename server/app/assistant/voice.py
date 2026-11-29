"""Text to speech on the server with Supertonic 3 (on-device ONNX, English, French and Arabic): the phone
plays the WAV instead of using its own voices, so every phone sounds the same in all three languages."""

import io
import logging
import threading
from pathlib import Path

import numpy as np
import soundfile

log = logging.getLogger(__name__)

LANGUAGES = ("en", "fr", "ar")


class Voice:
    """Loads the model (about 400 MB, downloaded once) on first use."""

    def __init__(self, model_dir: Path, voice_name: str = "F1", speed: float = 1.05) -> None:
        self.model_dir = model_dir
        self.voice_name = voice_name
        self.speed = speed
        self._tts = None
        self._style = None
        self._lock = threading.Lock()  # One synthesis at a time: the ONNX session already uses every core

    @property
    def ready(self) -> bool:
        return self._tts is not None

    def load(self) -> None:
        with self._lock:
            if self._tts is None:
                from supertonic import TTS

                use_gpu_if_possible()
                tts = TTS(model_dir=self.model_dir, auto_download=True)
                self._style = tts.get_voice_style(voice_name=self.voice_name)
                self._tts = tts
                log.info("Supertonic voice ready (%s)", self.voice_name)

    def wav(self, text: str, language: str) -> bytes:
        self.load()
        with self._lock:
            audio, _ = self._tts.synthesize(text, voice_style=self._style, speed=self.speed, lang=language)
        buffer = io.BytesIO()
        soundfile.write(buffer, np.asarray(audio, np.float32).squeeze(), self._tts.sample_rate, format="WAV", subtype="PCM_16")
        return buffer.getvalue()


def use_gpu_if_possible() -> None:
    """Supertonic only asks ONNX Runtime for the CPU (about 2 s a sentence). With the onnxruntime-gpu
    package and an NVIDIA GPU it takes 0.1-0.3 s; with plain onnxruntime it stays on the CPU."""
    import onnxruntime
    import supertonic.loader

    from app.assistant.speech import add_cuda12_libraries

    if "CUDAExecutionProvider" not in onnxruntime.get_available_providers():
        return
    add_cuda12_libraries()
    try:
        onnxruntime.preload_dlls()  # Finds the CUDA 12 DLLs; without it the GPU silently isn't used
    except Exception as exc:
        log.warning("CUDA libraries for the voice not found, using the CPU: %s", exc)
        return
    supertonic.loader.DEFAULT_ONNX_PROVIDERS = ["CUDAExecutionProvider", "CPUExecutionProvider"]

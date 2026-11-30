"""CLIP embeddings: frames and text queries become vectors in the same space,
so "a red door" lands near frames that show one, without any OCR text.

MobileCLIP2-S2 (Apple, via open_clip): 512-dimensional, more accurate than the
original CLIP ViT-B/32 and smaller (380 MB vs 580 MB). Its text side is
English-only; questions in Arabic or French are translated before searching (Phase 5).
"""

import logging
import threading
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)

EMBEDDING_DIM = 512  # Must match the vector(512) column in db/schema.sql


def normalize(vector: np.ndarray) -> np.ndarray:
    vector = vector.astype(np.float32).ravel()
    norm = np.linalg.norm(vector)
    return vector / norm if norm else vector


class ClipEmbedder:
    """Loads the model on first use. Safe to call from several threads."""

    def __init__(
        self,
        model_name: str = "MobileCLIP2-S2",
        pretrained: str = "dfndr2b",
        device: str = "cpu",
        cache_dir: Path | None = None,
    ) -> None:
        self.model_name = model_name
        self.pretrained = pretrained
        self.device = device
        self.cache_dir = cache_dir
        self._model = None
        self._preprocess = None
        self._tokenizer = None
        self._lock = threading.Lock()

    @property
    def ready(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        with self._lock:
            if self._model is not None:
                return
            import open_clip  # Heavy import (PyTorch), only when embeddings are used

            model, _, preprocess = open_clip.create_model_and_transforms(
                self.model_name,
                pretrained=self.pretrained,
                device=self.device,
                cache_dir=str(self.cache_dir) if self.cache_dir else None,
            )
            model.eval()
            self._tokenizer = open_clip.get_tokenizer(self.model_name)
            self._preprocess = preprocess
            self._model = model
        dim = len(self.embed_text("a photo"))
        if dim != EMBEDDING_DIM:
            raise ValueError(f"{self.model_name} makes {dim}-dimensional embeddings, the database expects {EMBEDDING_DIM}")
        log.info("CLIP ready: %s (%s) on %s", self.model_name, self.pretrained, self.device)

    def embed_image(self, image: np.ndarray) -> np.ndarray:
        import torch
        from PIL import Image

        self.load()
        rgb = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        with self._lock, torch.no_grad():
            pixels = self._preprocess(rgb).unsqueeze(0).to(self.device)
            features = self._model.encode_image(pixels)
        return normalize(features.cpu().numpy())

    def embed_images(self, images: list[np.ndarray]) -> np.ndarray:
        """One row per image, in one pass: much faster than one call each (the card check sends 15 tiles)."""
        import torch
        from PIL import Image

        self.load()
        rgbs = [Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)) for image in images]
        with self._lock, torch.no_grad():
            pixels = torch.stack([self._preprocess(rgb) for rgb in rgbs]).to(self.device)
            features = self._model.encode_image(pixels).cpu().numpy()
        return features / np.linalg.norm(features, axis=1, keepdims=True)

    def embed_text(self, text: str) -> np.ndarray:
        import torch

        if self._model is None:
            self.load()
        with self._lock, torch.no_grad():
            tokens = self._tokenizer([text]).to(self.device)
            features = self._model.encode_text(tokens)
        return normalize(features.cpu().numpy())

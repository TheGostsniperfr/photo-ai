"""CLIP ViT-L/14 — generates semantic embeddings for Qdrant."""

from pathlib import Path
from PIL import Image
from sentence_transformers import SentenceTransformer
import torch


class ClipProcessor:
    MODEL_NAME = "clip-ViT-L-14"

    def __init__(self, device: str | None = None):
        self._device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._model = SentenceTransformer(self.MODEL_NAME, device=self._device)

    def embed_images(self, paths: list[Path]) -> list[list[float]]:
        images = [Image.open(p).convert("RGB") for p in paths]
        embeddings = self._model.encode(images, convert_to_numpy=True, batch_size=len(images))
        return [e.tolist() for e in embeddings]

    def embed_image(self, path: Path) -> list[float]:
        return self.embed_images([path])[0]

    def embed_text(self, text: str) -> list[float]:
        return self._model.encode(text, convert_to_numpy=True).tolist()

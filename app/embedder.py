from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel, CLIPVisionModelWithProjection


def l2_normalize(x: np.ndarray) -> np.ndarray:
    denom = np.linalg.norm(x, axis=1, keepdims=True) + 1e-12
    return x / denom


class ImageEmbedder:
    def __init__(self, model_name: str, revision: str | None = None, device: str = "auto") -> None:
        self.device = self._resolve_device(device)
        self.is_dinov2 = model_name.startswith("facebook/dinov2-")
        if self.is_dinov2:
            self.model = AutoModel.from_pretrained(model_name, revision=revision, use_safetensors=True)
        else:
            self.model = CLIPVisionModelWithProjection.from_pretrained(model_name, revision=revision)
        self.model.eval()
        self.model.to(self.device)
        self.processor = AutoImageProcessor.from_pretrained(model_name, revision=revision)
        self.model_name = model_name
        self.model_revision = revision or "main"

    @property
    def model_version(self) -> str:
        return f"{self.model_name}@{self.model_revision}"

    def _resolve_device(self, preferred: str) -> str:
        if preferred != "auto":
            return preferred
        if torch.cuda.is_available():
            return "cuda"
        mps_ok = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        if mps_ok:
            return "mps"
        return "cpu"

    def encode_images(self, images: Sequence[Image.Image]) -> np.ndarray:
        if not images:
            raise ValueError("At least one image is required")

        inputs = self.processor(images=list(images), return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.inference_mode():
            output = self.model(**inputs)
            features = output.last_hidden_state[:, 0] if self.is_dinov2 else output.image_embeds
            features = features.detach().cpu().float().numpy()
            return l2_normalize(features.astype(np.float32))

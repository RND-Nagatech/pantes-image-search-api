from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

import app.embedder as embedder_module


class FakeVisionModel:
    def eval(self):
        return self

    def to(self, _device):
        return self

    def __call__(self, **_inputs):
        return SimpleNamespace(image_embeds=torch.tensor([[3.0, 4.0]]))


class FakeProcessor:
    def __call__(self, *, images, return_tensors):
        assert len(images) == 1
        assert return_tensors == "pt"
        return {"pixel_values": torch.ones((1, 3, 2, 2))}


def test_vision_only_clip_embedding_is_normalized(monkeypatch):
    monkeypatch.setattr(embedder_module.CLIPVisionModelWithProjection, "from_pretrained", lambda *_a, **_kw: FakeVisionModel())
    monkeypatch.setattr(embedder_module.AutoImageProcessor, "from_pretrained", lambda *_a, **_kw: FakeProcessor())
    embedder = embedder_module.ImageEmbedder("fake/clip", device="cpu")
    vectors = embedder.encode_images([Image.new("RGB", (2, 2))])
    np.testing.assert_allclose(vectors, [[0.6, 0.8]])


@pytest.mark.parametrize("model_name,dimensions", [
    ("facebook/dinov2-small", 384),
    ("facebook/dinov2-base", 768),
])
def test_dinov2_uses_cls_token_and_one_view(monkeypatch, model_name, dimensions):
    class FakeDino(FakeVisionModel):
        def __call__(self, **_inputs):
            hidden = torch.zeros((1, 2, dimensions))
            hidden[0, 0, :2] = torch.tensor([3.0, 4.0])
            hidden[0, 1, 0] = 100.0
            return SimpleNamespace(last_hidden_state=hidden)

    monkeypatch.setattr(embedder_module.AutoModel, "from_pretrained", lambda *_a, **_kw: FakeDino())
    monkeypatch.setattr(embedder_module.AutoImageProcessor, "from_pretrained", lambda *_a, **_kw: FakeProcessor())
    embedder = embedder_module.ImageEmbedder(model_name, device="cpu")
    vectors = embedder.encode_images([Image.new("RGB", (2, 2))])
    assert vectors.shape == (1, dimensions)
    np.testing.assert_allclose(vectors[:, :2], [[0.6, 0.8]])
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0)
    with pytest.raises(ValueError, match="At least one"):
        embedder.encode_images([])

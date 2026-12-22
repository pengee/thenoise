"""DINOv3 feature tower for Direct3D-V3 (port of ``models/image_encoder.py``).

The stage checkpoints carry only the denoiser; the image conditioner is a separate
Hugging Face model (``facebook/dinov3-vith16plus-pretrain-lvd1689m``), so this does not
go through TheNoise's safetensors ``Header`` path the way Hunyuan's DINOv2 conditioner
does — it is ``from_pretrained``-loaded and parked beside the DiT. The forward is
faithful: bicubic-resize to the stage's ``image_size``, ImageNet-normalise, then read
the four block outputs ``(4, 8, 16, 32)`` each through the tower's final ``norm`` and
concatenate them along the feature axis into the cross-attention context.

``transformers`` is imported lazily so the module loads (and the rest of the port is
importable and testable) without it installed.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

#: The DINOv3 blocks whose outputs the geometry checkpoints were trained on.
DINO_FEATURE_LAYERS = (4, 8, 16, 32)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _normalize(image: torch.Tensor) -> torch.Tensor:
    """ImageNet mean/std over ``[B, 3, H, W]`` without pulling in ``torchvision``."""
    mean = image.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = image.new_tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return (image - mean) / std


class DINOv3FeatureExtractor(nn.Module):
    """Extract the four DINOv3 block outputs, concatenated, as cross-attention context."""

    def __init__(self, model_name_or_path, *, dtype, local_files_only=False, subfolder="", revision=None):
        super().__init__()
        from transformers import DINOv3ViTModel  # lazy: the tower is an external HF model

        self.backbone = DINOv3ViTModel.from_pretrained(
            model_name_or_path,
            dtype=dtype,
            local_files_only=local_files_only,
            subfolder=subfolder,
            revision=revision,
        )
        self.eval()

    @torch.inference_mode()
    def forward(self, image: torch.Tensor, image_size: int) -> torch.Tensor:
        backbone = self.backbone
        weight = backbone.embeddings.patch_embeddings.weight
        image = image.to(device=weight.device, dtype=torch.float32)
        if image.shape[-2:] != (image_size, image_size):
            image = F.interpolate(
                image, size=(image_size, image_size), mode="bicubic", align_corners=False, antialias=True
            )
        image = _normalize(image).to(weight.dtype)
        tokens = backbone.embeddings(image)
        positions = backbone.rope_embeddings(image)

        # Transformers exposes the blocks on the backbone or its nested encoder.
        blocks = getattr(backbone, "model", backbone).layer
        features = []
        for depth, block in enumerate(blocks, start=1):
            tokens = block(tokens, position_embeddings=positions)
            if depth in DINO_FEATURE_LAYERS:
                features.append(backbone.norm(tokens))
        return torch.cat(features, dim=-1)


__all__ = ["DINO_FEATURE_LAYERS", "DINOv3FeatureExtractor", "IMAGENET_MEAN", "IMAGENET_STD"]

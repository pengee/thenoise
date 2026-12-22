"""DINOv2 feature tower and the reference fit for VecShape (port of ``models/image_encoder.py``
plus the tensor half of ``utils/image.py``).

The conditioner is a separate Hugging Face model (``facebook/dinov2-large``); its
``last_hidden_state`` (CLS + patches, 1024 wide) is the cross-attention context — the
released forward reads no intermediate layers. ``transformers`` is imported lazily so
this module loads without it, and ``torchvision`` is not used at all: the bilinear
resize (with antialias, as torchvision's default does for tensors) and the ImageNet
normalisation are reproduced with ``torch.nn.functional`` and inline mean/std.

Two intentional departures from the released shapes:

* The released ``forward`` returned ``cat(cond, zeros)`` — the CFG batch with the
  conditioned tokens first. Here ``forward`` answers the conditional context alone,
  and the adapter builds :meth:`DINOv2FeatureExtractor.unconditional` (the same
  zeros) when guidance runs.
* The released ``prepare_image`` ran BiRefNet over opaque pictures first; that
  segmenter is not rebuilt here (Direct3D-V3 already ships a port, which the
  adapter reaches for best-effort). :func:`fit_reference` is everything downstream
  of the cutout: crop to the alpha bbox, composite over white, pad to a square
  canvas, bilinear to ``canvas_size``.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

#: DINOv2's pretraining statistics.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def dino_normalize(pixels: torch.Tensor) -> torch.Tensor:
    """ImageNet mean/std over ``[B, 3, H, W]`` in ``[0, 1]``, without ``torchvision``."""
    mean = pixels.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = pixels.new_tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return (pixels - mean) / std


def fit_reference(image, canvas_size: int = 1024) -> Image.Image:
    """One picture as the released pipeline would feed the tower: a foreground cutout
    cropped to its alpha bbox and composited over white, padded to a square canvas,
    resized bilinear to ``canvas_size``. An image without transparency is the whole
    canvas (upstream segmented one in first; the adapter does that when it can)."""
    if not isinstance(image, Image.Image):
        with Image.open(image) as source:
            image = source.copy()
    if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
        rgba = np.asarray(image.convert("RGBA"))
        alpha = rgba[..., 3]
        rows, cols = np.nonzero(alpha)
        if rows.size >= 0.001 * alpha.size:
            rgba = rgba[rows.min():rows.max() + 1, cols.min():cols.max() + 1]
        coverage = rgba[..., 3:] / 255.0
        rgb = (255.0 * (1.0 - coverage) + rgba[..., :3] * coverage).astype(np.uint8)
    else:
        rgb = np.asarray(image.convert("RGB"))
    foreground = Image.fromarray(rgb)
    side = max(foreground.size)
    canvas = Image.new("RGB", (side, side), "white")
    canvas.paste(foreground, ((side - foreground.width) // 2, (side - foreground.height) // 2))
    return canvas.resize((canvas_size, canvas_size), Image.Resampling.BILINEAR)


def pil_to_unit(image: Image.Image) -> torch.Tensor:
    """An RGB PIL image -> the ``[1, 3, H, W]`` float tensor in ``[0, 1]`` the tower takes."""
    array = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(np.ascontiguousarray(array.transpose(2, 0, 1))).unsqueeze(0)


class DINOv2FeatureExtractor(torch.nn.Module):
    """DINOv2 over the fitted picture; ``last_hidden_state`` is the whole context."""

    def __init__(self, model_name_or_path, revision=None, image_size=518,
                 local_files_only=False, dtype: torch.dtype | None = None):
        super().__init__()
        from transformers import AutoModel  # lazy: the tower is an external HF model

        self.image_size = image_size
        self.backbone = AutoModel.from_pretrained(
            model_name_or_path, revision=revision, local_files_only=local_files_only,
            **({} if dtype is None else {"dtype": dtype}),
        )
        self.eval().requires_grad_(False)

    @torch.inference_mode()
    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """``[B, 3, H, W]`` in ``[0, 1]`` -> ``[B, 1 + side^2, hidden]`` of context."""
        weight = next(self.backbone.parameters())
        pixels = image.to(device=weight.device, dtype=torch.float32)
        if pixels.shape[-2:] != (self.image_size, self.image_size):
            pixels = F.interpolate(pixels, size=(self.image_size, self.image_size),
                                   mode="bilinear", align_corners=False, antialias=True)
        pixels = dino_normalize(pixels).to(weight.dtype)
        return self.backbone(pixels).last_hidden_state

    def unconditional(self, like: torch.Tensor) -> torch.Tensor:
        """The null context: zeros shaped like the conditioned one, as upstream built it."""
        return torch.zeros_like(like)


__all__ = ["DINOv2FeatureExtractor", "IMAGENET_MEAN", "IMAGENET_STD",
           "dino_normalize", "fit_reference", "pil_to_unit"]

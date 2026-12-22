"""The reference-image front end Direct3D-V3 expects (port of ``utils/image.py``).

Two pieces, both CUDA-free:

* :func:`prepare_image` turns an RGBA cutout into the ``[1, 3, 1536, 1536]`` float
  tensor in ``[0, 1]`` the DINOv3 tower is fed. Upstream builds it with
  ``torchvision.transforms``; TheNoise ships no torchvision, so the same steps are
  reproduced with Pillow + numpy + torch: crop to the foreground bbox, composite over
  127-gray, **the BGR channel flip the reference carries**, white-pad to a square, and
  a bilinear resize to 1536². Getting the channel order wrong shifts every
  conditioning vector, so it is reproduced literally (see the note below).

* :class:`BackgroundRemover` wraps BiRefNet (``ZhengPeng7/BiRefNet``) to make that
  cutout. Its ``transformers`` import is lazy: the module loads, and only building the
  remover needs the network's remote code.
"""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image, ImageOps

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def prepare_image(image) -> torch.Tensor:
    """An RGBA cutout -> the ``[1, 3, 1536, 1536]`` tensor in ``[0, 1]`` the tower takes."""
    if not isinstance(image, Image.Image):
        with Image.open(image) as source:
            image = source.copy()
    if image.mode != "RGBA":
        raise ValueError("A background-removed image must be RGBA.")
    rgba = np.asarray(image)
    foreground = rgba[:, :, 3] > 0
    if foreground.mean() >= 0.001:
        rows, cols = np.where(foreground)
        rgba = rgba[rows.min() : rows.max() + 1, cols.min() : cols.max() + 1]
    alpha = rgba[:, :, 3:] / 255.0
    rgb = (127 * (1 - alpha) + rgba[:, :, :3] * alpha).astype(np.uint8)
    # Upstream hands the composited array to ``Image.fromarray`` reversed, so the RGB it
    # builds is really BGR; the tower was fed exactly that, so the reversal is kept.
    image = Image.fromarray(rgb[:, :, ::-1])
    width, height = image.size
    side = max(width, height)
    left, top = (side - width) // 2, (side - height) // 2
    padded = ImageOps.expand(
        image, border=(left, top, side - width - left, side - height - top), fill=255
    )
    resized = padded.resize((1536, 1536), Image.BILINEAR)
    array = np.asarray(resized, dtype=np.float32) / 255.0
    return torch.from_numpy(array.transpose(2, 0, 1).copy()).unsqueeze(0)


class BackgroundRemover:
    """BiRefNet foreground segmentation, run on demand and parked back on the CPU."""

    def __init__(self, local_files_only: bool = False):
        from transformers import AutoModelForImageSegmentation  # lazy: needs remote code

        self.model = AutoModelForImageSegmentation.from_pretrained(
            "ZhengPeng7/BiRefNet",
            trust_remote_code=True,
            local_files_only=local_files_only,
        ).eval()

    @staticmethod
    def _preprocess(rgb: Image.Image) -> torch.Tensor:
        """The remover's own fit: 1024², ``[0,1]``, ImageNet-normalised."""
        resized = rgb.resize((1024, 1024), Image.BILINEAR)
        array = np.asarray(resized, dtype=np.float32) / 255.0
        mean = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(3, 1, 1)
        std = np.array(IMAGENET_STD, dtype=np.float32).reshape(3, 1, 1)
        return torch.from_numpy(((array - mean) / std).transpose(2, 0, 1).copy())

    def __call__(self, image, device) -> Image.Image:
        if isinstance(image, Image.Image):
            rgb = image.convert("RGB")
        else:
            with Image.open(image) as source:
                rgb = source.convert("RGB")
        batch = self._preprocess(rgb).unsqueeze(0).to(device)
        self.model.to(device)
        try:
            if device.type == "cuda":
                with torch.autocast("cuda", dtype=torch.float16):
                    alpha = self.model(batch)[-1].sigmoid()[0, 0].cpu()
            else:
                alpha = self.model(batch)[-1].sigmoid()[0, 0].cpu()
        finally:
            self.model.cpu()
        mask = Image.fromarray((alpha.numpy() * 255.0).astype(np.uint8)).resize(rgb.size)
        rgb = rgb.copy()
        rgb.putalpha(mask)
        return rgb


__all__ = ["BackgroundRemover", "IMAGENET_MEAN", "IMAGENET_STD", "prepare_image"]

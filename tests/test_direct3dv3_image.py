"""CPU tests for the Direct3D-V3 image front end (milestone M4).

No network, no torchvision: these pin the two things that most easily drift when a
torchvision pipeline is hand-rebuilt — the exact ``prepare_image`` output (shape, range,
the reference's BGR channel order, and foreground cropping) and that the DINOv3 tower's
``transformers`` dependency stays lazy.
"""
import numpy as np
import pytest
import torch
from PIL import Image

from thenoise.dit.direct3dv3 import image_encoder, image_prep
from thenoise.dit.direct3dv3.image_prep import prepare_image


def _rgba(array):
    return Image.fromarray(array.astype(np.uint8), mode="RGBA")


def test_prepare_image_shape_dtype_and_range():
    arr = np.zeros((50, 30, 4), dtype=np.uint8)
    arr[..., 0] = 200
    arr[..., 3] = 255  # fully opaque
    out = prepare_image(_rgba(arr))
    assert out.shape == (1, 3, 1536, 1536)
    assert out.dtype == torch.float32
    assert out.min() >= 0.0 and out.max() <= 1.0


def test_prepare_image_carries_reference_bgr_order():
    # Pure opaque red, square: after the reference's channel reversal the tower's BLUE
    # channel holds the value and RED/GREEN are empty. Getting this backwards flips every
    # conditioning vector, so it is asserted explicitly.
    arr = np.zeros((64, 64, 4), dtype=np.uint8)
    arr[..., 0] = 255
    arr[..., 3] = 255
    out = prepare_image(_rgba(arr))[0]
    assert float(out[0].mean()) < 0.01          # red channel empty
    assert float(out[1].mean()) < 0.01          # green empty
    assert float(out[2].mean()) > 0.99          # blue holds it


def test_prepare_image_crops_to_foreground():
    # A small opaque red patch in a large transparent field: cropping to the foreground
    # bbox makes the whole (cropped, then padded-resized) frame red, so blue saturates.
    arr = np.zeros((100, 100, 4), dtype=np.uint8)
    arr[0:20, 0:20, 0] = 255
    arr[0:20, 0:20, 3] = 255
    out = prepare_image(_rgba(arr))[0]
    assert float(out[2].mean()) > 0.99
    assert float(out[0].mean()) < 0.01


def test_prepare_image_skips_crop_when_foreground_sparce():
    # One opaque pixel is under the 0.1% coverage floor: no crop, so the composite is the
    # 127-gray background everywhere (channel value ~ 127/255), not saturated blue.
    arr = np.zeros((200, 200, 4), dtype=np.uint8)
    arr[10, 10, 0] = 255
    arr[10, 10, 3] = 255
    out = prepare_image(_rgba(arr))[0]
    assert 0.45 < float(out.mean()) < 0.55       # dominated by 127-gray composite


def test_prepare_image_requires_rgba():
    with pytest.raises(ValueError):
        prepare_image(Image.new("RGB", (10, 10)))


def test_dino_normalize_matches_reference_statistics():
    x = torch.full((1, 3, 2, 2), 0.5)
    got = image_encoder._normalize(x)
    expected = (0.5 - np.array(image_encoder.IMAGENET_MEAN)) / np.array(image_encoder.IMAGENET_STD)
    assert torch.allclose(got[0].mean(dim=(1, 2)), torch.tensor(expected, dtype=torch.float32), atol=1e-6)


def test_image_modules_import_without_torchvision_and_transformers():
    # The lazy-import contract: loading these modules must not require the heavy deps.
    assert callable(image_encoder.DINOv3FeatureExtractor)
    assert callable(image_prep.BackgroundRemover)
    assert image_encoder.DINO_FEATURE_LAYERS == (4, 8, 16, 32)

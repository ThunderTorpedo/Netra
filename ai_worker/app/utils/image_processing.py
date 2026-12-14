"""Image decoding, resizing, normalization, and optical restoration helpers."""

from __future__ import annotations

import logging

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

MODEL_INPUT_SIZE = (224, 224)


def decode_image_bytes(raw_bytes: bytes) -> np.ndarray:
    """Decode raw JPEG/PNG bytes into a BGR numpy array."""
    np_arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Failed to decode image: file may be corrupt or unsupported format.")
    logger.debug("Decoded image: shape=%s, dtype=%s", image.shape, image.dtype)
    return image


def bgr_to_rgb(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def resize_for_model(image: np.ndarray, size: tuple[int, int] = MODEL_INPUT_SIZE) -> np.ndarray:
    """Resize an image to (height, width)."""
    return cv2.resize(image, (size[1], size[0]), interpolation=cv2.INTER_LINEAR)


def normalize_for_model(image: np.ndarray) -> np.ndarray:
    return image.astype(np.float32) / 255.0


def to_grayscale(image: np.ndarray) -> np.ndarray:
    if len(image.shape) == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def image_to_pil(image: np.ndarray) -> Image.Image:
    rgb = bgr_to_rgb(image)
    return Image.fromarray(rgb)


def apply_optical_restoration(
    image_bgr: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
    unsharp_weight_enhanced: float = 1.3,
    unsharp_weight_gaussian: float = -0.3,
    gaussian_sigma: float = 3.0,
) -> np.ndarray:
    """Enhance retinal contrast via L-channel CLAHE in CIE L*a*b* space and unsharp masking."""
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_enhanced = clahe.apply(l_channel)

    enhanced_lab = cv2.merge((l_enhanced, a_channel, b_channel))
    enhanced_bgr = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)

    gaussian = cv2.GaussianBlur(enhanced_bgr, (0, 0), sigmaX=gaussian_sigma)
    restored = cv2.addWeighted(
        enhanced_bgr,
        unsharp_weight_enhanced,
        gaussian,
        unsharp_weight_gaussian,
        0,
    )
    return np.clip(restored, 0, 255).astype(np.uint8)


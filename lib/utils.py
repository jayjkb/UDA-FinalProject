from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from skimage import io
from skimage.util import img_as_float, img_as_ubyte


def load_image(path: str, as_gray: bool = True) -> np.ndarray:
    """Load an image from path and convert to float format (0-1 range)."""
    return img_as_float(io.imread(path, as_gray=as_gray))


def save_image(image: np.ndarray, path: str) -> None:
    """Save a float image (0-1 range) to path as uint8."""
    io.imsave(path, img_as_ubyte(np.clip(image, 0, 1)))


def to_uint8(image: np.ndarray) -> np.ndarray:
    """Convert float image (0-1 range) to uint8 (0-255 range)."""
    return img_as_ubyte(np.clip(image, 0, 1))


def to_float(image: np.ndarray) -> np.ndarray:
    """Convert image to float format (0-1 range)."""
    return img_as_float(image)


def ensure_grayscale(image: np.ndarray) -> np.ndarray:
    """Ensure image is grayscale. If RGB, convert to grayscale."""
    if image.ndim == 3:
        # Use luminance formula: 0.2989 R + 0.5870 G + 0.1140 B
        return np.dot(image[..., :3], [0.2989, 0.5870, 0.1140])
    return image


def grayscale_to_rgb(image: np.ndarray) -> np.ndarray:
    """Convert grayscale image to RGB by stacking channels."""
    if image.ndim == 2:
        return np.stack([image] * 3, axis=-1)
    return image
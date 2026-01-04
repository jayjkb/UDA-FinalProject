from __future__ import annotations

from typing import Literal

import numpy as np
import cv2
from skimage.segmentation import find_boundaries

from .utils import grayscale_to_rgb, to_uint8


def get_segment_boundaries(
    segments: np.ndarray,
    mode: Literal['thick', 'inner', 'outer'] = 'thick'
) -> np.ndarray:
    """
    Extract boundaries from segmentation.
    
    Parameters:
        segments: Segment label map
        mode: Boundary mode ('thick', 'inner', 'outer')
    
    Returns:
        Binary boundary mask
    """
    return find_boundaries(segments, mode=mode)


def mean_shift_segmentation(
    image: np.ndarray,
    sp: int = 20,
    sr: int = 40
) -> np.ndarray:
    """
    Apply Mean-Shift segmentation using OpenCV's pyramid Mean-Shift filtering.
    
    Parameters:
        image: Input image (grayscale or RGB float 0-1)
        sp: Spatial radius - defines how far in the image (x, y) the algorithm
            looks when comparing pixels
        sr: Color radius - defines how similar the colors must be for pixels to
            be considered part of the same region
    
    Returns:
        Segment label map
    """
    # Handle both grayscale and RGB input
    if image.ndim == 3:
        # Already RGB, use directly
        image_rgb = image
        height, width = image.shape[:2]
    else:
        # Grayscale, convert to RGB
        image_rgb = grayscale_to_rgb(image)
        height, width = image.shape
    
    # Convert to uint8 for OpenCV
    image_uint8 = to_uint8(image_rgb)
    
    # Apply Mean-Shift filtering
    filtered = cv2.pyrMeanShiftFiltering(image_uint8, sp=sp, sr=sr)
    
    # Convert filtered image to segment labels
    # Reshape to (height*width, 3) for clustering
    pixels = filtered.reshape(-1, 3)
    
    # Find unique colors (segments) by rounding to reduce noise
    # Round colors to reduce precision and group similar colors
    rounded_pixels = np.round(pixels / 10) * 10
    
    # Create labels by finding unique color combinations
    _, labels_flat = np.unique(
        rounded_pixels, axis=0, return_inverse=True
    )
    
    # Reshape back to image dimensions
    segmentation = labels_flat.reshape(height, width).astype(np.int32)
    
    # Ensure labels start from 1 (0 reserved for background if needed)
    segmentation = segmentation + 1
    
    return segmentation
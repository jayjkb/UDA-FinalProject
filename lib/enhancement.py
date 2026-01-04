from __future__ import annotations

import numpy as np
from skimage import exposure
from skimage.filters import unsharp_mask
from skimage.restoration import denoise_bilateral, denoise_nl_means, estimate_sigma

from .utils import ensure_grayscale


def bilateral_filter(
    image: np.ndarray,
    sigma_color: float = 0.05,
    sigma_spatial: float = 15.0
) -> np.ndarray:
    """
    Apply bilateral filtering to reduce noise while preserving edges.
    
    Parameters:
        image: Input image (grayscale float 0-1)
        sigma_color: Standard deviation for intensity distance
        sigma_spatial: Standard deviation for spatial distance
    
    Returns:
        Filtered image
    """
    image = ensure_grayscale(image)

    return denoise_bilateral(
        image,
        sigma_color=sigma_color,
        sigma_spatial=sigma_spatial,
        channel_axis=None
    )


def sharpen(
    image: np.ndarray,
    radius: float = 1.0,
    amount: float = 1.5
) -> np.ndarray:
    """
    Apply unsharp mask sharpening.
    
    Parameters:
        image: Input image (grayscale float 0-1)
        radius: Radius of the Gaussian blur
        amount: Strength of sharpening
    
    Returns:
        Sharpened image
    """
    image = ensure_grayscale(image)

    return unsharp_mask(image, radius=radius, amount=amount)


def nl_means_denoise(
    image: np.ndarray,
    h_factor: float = 0.8,
    patch_size: int = 5,
    patch_distance: int = 6
) -> np.ndarray:
    """
    Apply non-local means denoising.
    
    Parameters:
        image: Input image (grayscale float 0-1)
        h_factor: Factor to multiply estimated sigma for h parameter
        patch_size: Size of patches for denoising
        patch_distance: Maximum distance in pixels to search for patches
    
    Returns:
        Denoised image
    """
    image = ensure_grayscale(image)
    sigma_est = np.mean(estimate_sigma(image, channel_axis=None))

    return denoise_nl_means(
        image,
        h=h_factor * sigma_est,
        fast_mode=True,
        patch_size=patch_size,
        patch_distance=patch_distance,
        channel_axis=None
    )


def clahe(
    image: np.ndarray,
    clip_limit: float = 0.03,
    nbins: int = 256
) -> np.ndarray:
    """
    Apply Contrast Limited Adaptive Histogram Equalization (CLAHE).
    
    Parameters:
        image: Input image (grayscale float 0-1)
        clip_limit: Clipping limit (0.01-0.1, higher = more contrast)
        nbins: Number of bins for histogram
    
    Returns:
        CLAHE-enhanced image
    """
    image = ensure_grayscale(image)

    return exposure.equalize_adapthist(image, clip_limit=clip_limit, nbins=nbins)


def contrast_stretch(
    image: np.ndarray,
    low_percentile: float = 2.0,
    high_percentile: float = 98.0
) -> np.ndarray:
    """
    Apply contrast stretching using percentile-based rescaling.
    
    Parameters:
        image: Input image (grayscale float 0-1)
        low_percentile: Lower percentile for intensity clipping
        high_percentile: Upper percentile for intensity clipping
    
    Returns:
        Contrast-stretched image
    """
    image = ensure_grayscale(image)
    p_low, p_high = np.percentile(image, (low_percentile, high_percentile))
    
    return exposure.rescale_intensity(image, in_range=(p_low, p_high))
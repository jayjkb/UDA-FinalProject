from __future__ import annotations

import warnings
from typing import Optional

import numpy as np
import torch
from skimage.util import img_as_float

from lib.colorization_repo.colorizers import eccv16 as eccv16_model
from lib.colorization_repo.colorizers import siggraph17 as siggraph17_model
from lib.colorization_repo.colorizers import preprocess_img, postprocess_tens

from .utils import ensure_grayscale, to_uint8


def eccv16(image: np.ndarray, device: Optional[torch.device] = None) -> np.ndarray:
    """
    Apply ECCV16 colorization model.
    
    Colorful Image Colorization (Zhang et al., ECCV 2016)
    Paper: https://arxiv.org/abs/1603.08511
    
    Parameters:
        image: Input grayscale image (float 0-1)
        device: PyTorch device (auto-detected if None)
    
    Returns:
        RGB colorized image
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load model
    colorizer = eccv16_model(pretrained=True).eval()
    colorizer.to(device)
    
    # Prepare image
    image = ensure_grayscale(image)
    image_uint8 = to_uint8(image)
    image_rgb = np.stack([image_uint8] * 3, axis=-1)
    
    # Preprocess and colorize
    tens_l_orig, tens_l_rs = preprocess_img(image_rgb, HW=(256, 256))
    tens_l_rs = tens_l_rs.to(device)
    
    with torch.no_grad():
        out_ab = colorizer(tens_l_rs).cpu()
    
    # Suppress color space conversion warnings (out-of-gamut colors are handled by clipping)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', category=UserWarning, module='skimage.color')
        colorized_rgb = postprocess_tens(tens_l_orig, out_ab)
    return img_as_float(colorized_rgb)


def siggraph17(image: np.ndarray, device: Optional[torch.device] = None) -> np.ndarray:
    """
    Apply SIGGRAPH17 colorization model.
    
    Real-Time User-Guided Image Colorization with Learned Deep Priors
    (Zhang et al., SIGGRAPH 2017)
    Paper: https://arxiv.org/abs/1705.02999
    
    Parameters:
        image: Input grayscale image (float 0-1)
        device: PyTorch device (auto-detected if None)
    
    Returns:
        RGB colorized image
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load model
    colorizer = siggraph17_model(pretrained=True).eval()
    colorizer.to(device)
    
    # Prepare image
    image = ensure_grayscale(image)
    image_uint8 = to_uint8(image)
    image_rgb = np.stack([image_uint8] * 3, axis=-1)
    
    # Preprocess and colorize
    tens_l_orig, tens_l_rs = preprocess_img(image_rgb, HW=(256, 256))
    tens_l_rs = tens_l_rs.to(device)
    
    with torch.no_grad():
        out_ab = colorizer(tens_l_rs).cpu()
    
    # Suppress color space conversion warnings (out-of-gamut colors are handled by clipping)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', category=UserWarning, module='skimage.color')
        colorized_rgb = postprocess_tens(tens_l_orig, out_ab)
    return img_as_float(colorized_rgb)
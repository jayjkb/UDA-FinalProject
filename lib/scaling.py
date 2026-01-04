from __future__ import annotations

import os
import subprocess
import tempfile
from typing import Optional

import numpy as np
from skimage.transform import resize

from .utils import ensure_grayscale, load_image, save_image


def bicubic(image: np.ndarray, scale_factor: float = 2.0) -> np.ndarray:
    """
    Upscale image using bicubic interpolation.
    
    Parameters:
        image: Input image (grayscale float 0-1)
        scale_factor: Scaling factor
    
    Returns:
        Upscaled image
    """
    image = ensure_grayscale(image)
    new_shape = (
        int(image.shape[0] * scale_factor),
        int(image.shape[1] * scale_factor)
    )

    return resize(image, new_shape, order=3, anti_aliasing=True)


def realesrgan(
    image: np.ndarray,
    exe_path: str = "realesrgan_repo/realesrgan-ncnn-vulkan.exe",
    output_dir: str = "outputs",
    model_name: Optional[str] = None
) -> Optional[np.ndarray]:
    """
    Apply Real-ESRGAN super-resolution using external executable.
    
    Real-ESRGAN: https://github.com/xinntao/Real-ESRGAN
    Paper: "Real-ESRGAN: Training Real-World Blind Super-Resolution with Pure Synthetic Data"
    by Wang et al., ICCVW 2021. https://arxiv.org/abs/2107.10833
    
    Parameters:
        image: Input image (grayscale float 0-1)
        exe_path: Path to Real-ESRGAN executable
        output_dir: Directory for temporary files
        model_name: Optional model name to use
    
    Returns:
        Super-resolved image, or None if Real-ESRGAN is not available
    """
    if not os.path.exists(exe_path):
        print(f"[WARNING] Real-ESRGAN not found at {exe_path}")
        return None
    
    image = ensure_grayscale(image)

    with tempfile.TemporaryDirectory() as tmpdir:
        input_path = os.path.join(tmpdir, "input.png")
        output_path = os.path.join(tmpdir, "output.png")

        save_image(image, input_path)

        cmd = [exe_path, "-i", input_path, "-o", output_path]
        if model_name:
            cmd.extend(["-n", model_name])

        try:
            subprocess.run(
                cmd,
                check=True,
                capture_output=True,
                text=True,
            )
        except subprocess.CalledProcessError as e:
            print("[ERROR] Real-ESRGAN failed")
            print(e.stderr)
            return None

        if not os.path.isfile(output_path):
            print("[ERROR] Real-ESRGAN did not produce output")
            return None

        return load_image(output_path, as_gray=True)
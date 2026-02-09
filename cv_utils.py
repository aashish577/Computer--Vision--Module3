"""
cv_utils.py

Utility functions for:
- Building Gaussian kernels
- Spatial convolution
- Frequency-domain linear convolution via FFT (with padding + cropping)

This file is imported by blur_demo.py.

Author: (your name)
Course: CSC 8830 – Computer Vision
Assignment: Module 3
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import convolve2d
from scipy.fft import fft2, ifft2


@dataclass(frozen=True)
class ConvolutionMetrics:
    max_abs_diff: float
    rmse: float
    psnr_db: float


def gaussian_kernel2d(ksize: int, sigma: float, dtype=np.float64) -> np.ndarray:
    """
    Create a 2D Gaussian kernel normalized to sum to 1.

    Args:
        ksize: odd integer kernel size (e.g., 7, 11, 21)
        sigma: standard deviation of Gaussian (e.g., 1.0, 2.0, 3.0)
    """
    if ksize <= 0 or ksize % 2 == 0:
        raise ValueError("ksize must be a positive odd integer.")
    if sigma <= 0:
        raise ValueError("sigma must be > 0.")

    ax = np.arange(-(ksize // 2), ksize // 2 + 1, dtype=dtype)
    xx, yy = np.meshgrid(ax, ax, indexing="xy")
    kernel = np.exp(-(xx * xx + yy * yy) / (2.0 * sigma * sigma))
    kernel /= np.sum(kernel)
    return kernel


def spatial_convolve_same(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """
    Spatial-domain linear convolution with zero-padding at boundaries.
    Returns output of same HxW as input (like "same" mode).

    Supports grayscale (H,W) and color (H,W,C).
    """
    if image.ndim == 2:
        return convolve2d(image, kernel, mode="same", boundary="fill", fillvalue=0.0)
    if image.ndim == 3:
        out = np.zeros_like(image, dtype=np.float64)
        for c in range(image.shape[2]):
            out[..., c] = convolve2d(
                image[..., c], kernel, mode="same", boundary="fill", fillvalue=0.0
            )
        return out
    raise ValueError("image must be 2D (H,W) or 3D (H,W,C).")


def fft_convolve_same_linear(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """
    Frequency-domain linear convolution (not circular):
    - pad image and kernel to (H+kh-1, W+kw-1)
    - multiply FFTs
    - inverse FFT
    - crop to "same" size (HxW), matching spatial_convolve_same

    Important alignment detail:
    - The kernel is assumed centered (origin at kernel center).
    - For FFT multiplication, we shift kernel so its center maps to (0,0) in the padded array
      using ifftshift.

    Supports grayscale (H,W) and color (H,W,C).
    """
    if image.ndim == 2:
        return _fft_convolve_same_linear_2d(image, kernel)
    if image.ndim == 3:
        out = np.zeros_like(image, dtype=np.float64)
        for c in range(image.shape[2]):
            out[..., c] = _fft_convolve_same_linear_2d(image[..., c], kernel)
        return out
    raise ValueError("image must be 2D (H,W) or 3D (H,W,C).")


def _fft_convolve_same_linear_2d(img2d: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    img2d = np.asarray(img2d, dtype=np.float64)
    kernel = np.asarray(kernel, dtype=np.float64)

    H, W = img2d.shape
    kh, kw = kernel.shape

    # Full linear convolution size:
    P = H + kh - 1
    Q = W + kw - 1

    # Pad image:
    img_pad = np.zeros((P, Q), dtype=np.float64)
    img_pad[:H, :W] = img2d

    # Shift kernel so that its center corresponds to (0,0) for FFT convolution
    ker_pad = np.zeros((P, Q), dtype=np.float64)
    ker_pad[:kh, :kw] = kernel  # NO SHIFT


    F = fft2(img_pad)
    Hf = fft2(ker_pad)
    G = F * Hf
    g_full = ifft2(G).real

    # Crop to "same" output (aligned to kernel center)
    r0 = kh // 2
    c0 = kw // 2
    g_same = g_full[r0 : r0 + H, c0 : c0 + W]
    return g_same


def compute_metrics(a: np.ndarray, b: np.ndarray, data_range: float = 1.0) -> ConvolutionMetrics:
    """
    Compute similarity metrics between two arrays (same shape).
    Assumes values approximately in [0, data_range].
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    diff = a - b

    max_abs = float(np.max(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff * diff)))

    # PSNR
    eps = 1e-12
    if rmse < eps:
        psnr = float("inf")
    else:
        psnr = float(20.0 * np.log10(data_range) - 20.0 * np.log10(rmse))

    return ConvolutionMetrics(max_abs_diff=max_abs, rmse=rmse, psnr_db=psnr)

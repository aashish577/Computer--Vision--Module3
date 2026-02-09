"""
blur_demo.py

CSC 8830 – Computer Vision (Module 3)
Demonstration: Spatial-domain convolution blur vs Fourier-domain equivalent filtering.

What this script does:
1) Loads an input image (or generates a synthetic image if not provided).
2) Builds a Gaussian kernel.
3) Applies blur via:
   - Spatial-domain linear convolution
   - Frequency-domain multiplication (FFT) producing *linear* convolution via padding + cropping
4) Compares the results numerically (max abs diff, RMSE, PSNR).
5) Saves output images and a comparison grid to outputs/.

Run:
  python blur_demo.py
  python blur_demo.py --image data/your_image.jpg --ksize 21 --sigma 3.0 --show

Notes:
- A common mistake is to multiply FFTs at the original image size, which yields *circular convolution*.
  This script instead matches spatial convolution by doing *linear* convolution in the Fourier domain.

Author: (your name)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import cv2
import matplotlib.pyplot as plt

from cv_utils import (
    gaussian_kernel2d,
    spatial_convolve_same,
    fft_convolve_same_linear,
    compute_metrics,
)


def make_synthetic_image(h: int = 512, w: int = 512) -> np.ndarray:
    """
    Create a synthetic RGB test image with edges, gradients, and text.
    This is helpful to visualize blurring and verify correctness without external files.
    """
    img = np.zeros((h, w, 3), dtype=np.uint8)

    # Gradient background
    x = np.linspace(0, 1, w, dtype=np.float32)
    y = np.linspace(0, 1, h, dtype=np.float32)
    xx, yy = np.meshgrid(x, y)
    base = (0.6 * xx + 0.4 * yy)

    img[..., 0] = np.clip(255 * base, 0, 255).astype(np.uint8)
    img[..., 1] = np.clip(255 * (1 - base), 0, 255).astype(np.uint8)
    img[..., 2] = np.clip(255 * (0.5 + 0.5 * np.sin(8 * np.pi * xx)), 0, 255).astype(np.uint8)

    # Sharp shapes
    cv2.rectangle(img, (60, 60), (220, 220), (255, 255, 255), thickness=-1)
    cv2.circle(img, (370, 160), 90, (0, 0, 0), thickness=-1)
    cv2.line(img, (30, 460), (480, 300), (255, 255, 0), thickness=5)

    # Text edges
    cv2.putText(img, "Module 3", (40, 300), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (10, 10, 10), 3, cv2.LINE_AA)
    cv2.putText(img, "FFT vs Conv", (40, 350), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (240, 240, 240), 2, cv2.LINE_AA)

    return img


def load_image_rgb(image_path: Optional[str]) -> Tuple[np.ndarray, str]:
    """
    Load an image from disk as RGB uint8, or generate synthetic if image_path is None.
    Returns (rgb_uint8, label).
    """
    if image_path is None:
        return make_synthetic_image(), "synthetic"

    p = Path(image_path)
    if not p.exists():
        raise FileNotFoundError(f"Image path does not exist: {p}")

    bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"OpenCV failed to read image: {p}")

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return rgb, p.stem


def to_float01(rgb_uint8: np.ndarray) -> np.ndarray:
    return (rgb_uint8.astype(np.float64) / 255.0)


def to_uint8(rgb_float01: np.ndarray) -> np.ndarray:
    x = np.clip(rgb_float01 * 255.0, 0, 255)
    return x.astype(np.uint8)


def save_image(path: Path, rgb_float01: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rgb8 = to_uint8(rgb_float01)
    bgr8 = cv2.cvtColor(rgb8, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(path), bgr8)


def save_abs_diff_visual(path: Path, diff: np.ndarray) -> None:
    """
    Save an absolute difference visualization.
    Uses a per-pixel magnitude; normalizes for visibility.
    """
    path.parent.mkdir(parents=True, exist_ok=True)

    if diff.ndim == 3:
        mag = np.max(diff, axis=2)
    else:
        mag = diff

    mag = np.asarray(mag, dtype=np.float64)
    mag_norm = mag / (np.max(mag) + 1e-12)  # normalize to [0,1]
    plt.figure()
    plt.imshow(mag_norm, cmap="inferno")
    plt.title("Absolute Difference (normalized)")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def save_comparison_grid(
    path: Path,
    input_img: np.ndarray,
    spatial: np.ndarray,
    fourier: np.ndarray,
    abs_diff: np.ndarray,
) -> None:
    """
    Save a 2x2 grid comparison figure.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(10, 10))

    plt.subplot(2, 2, 1)
    plt.imshow(np.clip(input_img, 0, 1))
    plt.title("Input")
    plt.axis("off")

    plt.subplot(2, 2, 2)
    plt.imshow(np.clip(spatial, 0, 1))
    plt.title("Spatial (Convolution)")
    plt.axis("off")

    plt.subplot(2, 2, 3)
    plt.imshow(np.clip(fourier, 0, 1))
    plt.title("Fourier (FFT × Filter → IFFT)")
    plt.axis("off")

    plt.subplot(2, 2, 4)
    if abs_diff.ndim == 3:
        mag = np.max(abs_diff, axis=2)
    else:
        mag = abs_diff
    mag_norm = mag / (np.max(mag) + 1e-12)
    plt.imshow(mag_norm, cmap="inferno")
    plt.title("Abs Diff (normalized)")
    plt.axis("off")

    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Spatial vs Fourier blurring demo (linear convolution equivalence).")
    ap.add_argument("--image", type=str, default=None, help="Path to input image (optional). If omitted, uses synthetic.")
    ap.add_argument("--outdir", type=str, default="outputs", help="Output directory.")
    ap.add_argument("--ksize", type=int, default=21, help="Odd Gaussian kernel size (e.g., 7, 11, 21).")
    ap.add_argument("--sigma", type=float, default=3.0, help="Gaussian sigma (e.g., 1.0, 2.0, 3.0).")
    ap.add_argument("--gray", action="store_true", help="Process as grayscale instead of RGB.")
    ap.add_argument("--show", action="store_true", help="Display figures interactively (also saves outputs).")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    rgb8, label = load_image_rgb(args.image)
    img = to_float01(rgb8)

    if args.gray:
        # Convert to grayscale float in [0,1]
        gray = cv2.cvtColor(rgb8, cv2.COLOR_RGB2GRAY).astype(np.float64) / 255.0
        img_proc = gray
    else:
        img_proc = img

    kernel = gaussian_kernel2d(args.ksize, args.sigma)

    # Spatial-domain blur (linear conv with zero padding at boundaries)
    spatial = spatial_convolve_same(img_proc, kernel)

    # Fourier-domain blur (linear conv via FFT padding + cropping)
    fourier = fft_convolve_same_linear(img_proc, kernel)

    # Compare
    abs_diff = np.abs(spatial - fourier)
    metrics = compute_metrics(spatial, fourier, data_range=1.0)

    # Print metrics
    print("=== Spatial vs Fourier Blur Equivalence (Linear Convolution) ===")
    print(f"Input: {label}")
    print(f"Kernel: Gaussian ksize={args.ksize}, sigma={args.sigma}")
    print(f"max_abs_diff: {metrics.max_abs_diff:.6e}")
    print(f"RMSE        : {metrics.rmse:.6e}")
    print(f"PSNR (dB)   : {metrics.psnr_db if np.isfinite(metrics.psnr_db) else 'inf'}")

    # Save images
    if args.gray:
        # Save grayscale as pseudo-RGB for consistent viewing
        inp_rgb = np.stack([img_proc] * 3, axis=2)
        spatial_rgb = np.stack([spatial] * 3, axis=2)
        fourier_rgb = np.stack([fourier] * 3, axis=2)
    else:
        inp_rgb = img_proc
        spatial_rgb = spatial
        fourier_rgb = fourier

    save_image(outdir / "input.png", inp_rgb)
    save_image(outdir / "spatial_blur.png", spatial_rgb)
    save_image(outdir / "fourier_blur.png", fourier_rgb)
    save_abs_diff_visual(outdir / "abs_diff.png", abs_diff)
    save_comparison_grid(outdir / "comparison_grid.png", inp_rgb, spatial_rgb, fourier_rgb, abs_diff)

    # Save metrics
    metrics_dict = {
        "input": label,
        "ksize": int(args.ksize),
        "sigma": float(args.sigma),
        "max_abs_diff": metrics.max_abs_diff,
        "rmse": metrics.rmse,
        "psnr_db": metrics.psnr_db,
        "note": "Spatial and Fourier results should match (up to floating-point error) because FFT version uses linear convolution via padding + cropping."
    }
    with open(outdir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_dict, f, indent=2)

    with open(outdir / "metrics.txt", "w", encoding="utf-8") as f:
        for k, v in metrics_dict.items():
            f.write(f"{k}: {v}\n")

    if args.show:
        # Interactive display (also already saved to disk)
        plt.figure(figsize=(10, 10))
        plt.imshow(np.clip(inp_rgb, 0, 1))
        plt.title("Input")
        plt.axis("off")
        plt.show()

        plt.figure(figsize=(10, 10))
        plt.imshow(np.clip(spatial_rgb, 0, 1))
        plt.title("Spatial Blur (Convolution)")
        plt.axis("off")
        plt.show()

        plt.figure(figsize=(10, 10))
        plt.imshow(np.clip(fourier_rgb, 0, 1))
        plt.title("Fourier Blur (FFT × Filter → IFFT)")
        plt.axis("off")
        plt.show()

        # Difference visualization
        if abs_diff.ndim == 3:
            mag = np.max(abs_diff, axis=2)
        else:
            mag = abs_diff
        mag_norm = mag / (np.max(mag) + 1e-12)

        plt.figure(figsize=(10, 10))
        plt.imshow(mag_norm, cmap="inferno")
        plt.title("Abs Difference (normalized)")
        plt.axis("off")
        plt.show()


if __name__ == "__main__":
    main()

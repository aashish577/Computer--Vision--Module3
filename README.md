# CSC 8830 – Module 3: Spatial vs Fourier Blurring (Convolution Theorem)

This project implements image blurring using:
1) **Spatial filtering** via explicit **2D linear convolution** with a Gaussian kernel, and
2) **Frequency-domain filtering** by multiplying Fourier transforms (FFT), then inverse FFT.

It demonstrates that:
- **Convolution in space ↔ multiplication in frequency** (Convolution Theorem)
- The two blur outputs are numerically identical up to floating-point error **when we perform linear convolution in the Fourier domain (proper padding + cropping)**.

This repo is structured to match typical submission expectations for Module 3 (code + documentation + demo instructions).

---

## Requirements

- Python 3.9+ (3.10/3.11 recommended)
- Libraries:
  - numpy
  - opencv-python
  - scipy
  - matplotlib

Install all dependencies:
```bash
python -m pip install -r requirements.txt
```

---

## Quick start

### 1) Create a virtual environment (recommended)

**macOS / Linux**
```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

**Windows (PowerShell)**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### 2) Run the demo

If you don't provide an image, the script generates a synthetic test image automatically.

```bash
python blur_demo.py
```

Run with your own image:

```bash
python blur_demo.py --image data/your_image.jpg --ksize 21 --sigma 3.0
```

Outputs are saved into `outputs/`:
- `input.png`
- `spatial_blur.png`
- `fourier_blur.png`
- `abs_diff.png` (visualizes absolute difference)
- `comparison_grid.png` (side-by-side)
- `metrics.json` and `metrics.txt`

---

## What to look for (expected results)

The spatial blur and Fourier blur should match extremely closely.

The script prints metrics such as:
- **Max absolute difference**
- **RMSE**
- **PSNR**

Typical outcomes:
- `max_abs_diff` on the order of ~1e-6 to 1e-4 (depends on image + parameters)
- Very low RMSE
- Very high PSNR

If you incorrectly implement frequency filtering without padding, you get **circular convolution** artifacts and a much larger difference. This project explicitly avoids that by doing **linear convolution via FFT with padding**.

---

## Why spatial and Fourier methods are equivalent (key idea)

Let `f[x,y]` be an image and `h[x,y]` be a blur kernel (Gaussian).

### Spatial-domain filtering (convolution)
\[
g[x,y] = (f * h)[x,y] = \sum_m \sum_n f[m,n]\;h[x-m,\,y-n]
\]

### Frequency-domain filtering (Convolution Theorem)
Let \(\mathcal{F}\{\cdot\}\) denote the 2D Fourier transform:

\[
G[u,v] = F[u,v]\;H[u,v]
\]
\[
g[x,y] = \mathcal{F}^{-1}\{F[u,v]\;H[u,v]\}
\]

### Practical detail: padding matters
Multiplication of FFTs of same-sized arrays corresponds to **circular convolution**.  
To match spatial **linear** convolution with zero-padding at boundaries, we:
1) Zero-pad the image and kernel to size `(H+kh-1, W+kw-1)`
2) Multiply FFTs
3) Inverse FFT
4) Crop the central region to recover the `"same"` output size.

This is exactly what `blur_demo.py` does.

---

## How to record a working demonstration video (screen recording)

You want a short demo showing:
1) Running the script from terminal (or IDE)
2) The printed metrics proving equivalence
3) The generated output images in `outputs/`

### macOS (built-in)
- Open **QuickTime Player**
- File → **New Screen Recording**
- Record: run `python blur_demo.py --show`
- Stop recording, save the file.

### Windows 10/11 (built-in)
- Press **Win + G** (Xbox Game Bar)
- Start recording
- Run the script in terminal / show outputs folder
- Stop recording and save.

### Linux
- Use **OBS Studio** (common) or your desktop environment’s recorder.
- Record terminal + outputs folder.

Tip: Run with `--show` to pop up figures while still saving output files:
```bash
python blur_demo.py --show
```

---

## Files for your PDF submission
See `docs/report.md` for a ready-to-export report (you can convert it to PDF using your preferred tool, e.g., VS Code Markdown PDF extension, Typora, or pandoc).

---

## Notes
- The assignment statement is included in the provided PDF: see the linked file in this chat.
- Repo is intentionally minimal but “full-fledged”: code, documentation, reproducible outputs, and demo steps.
# Computer--Vision--Module3

# CSC 8830 – Computer Vision
## Module 3 Assignment Report: Image Blurring in Spatial vs Fourier Domain

**Student:** (Your Name)  
**Course:** CSC 8830: Computer Vision  
**Assignment:** Module 3  
**Repo:** (paste your GitHub repo link here)

---

## 1. Objective

Implement image blurring using a filtering approach and demonstrate that:
1) Blurring via **spatial-domain convolution** produces the same result as
2) Blurring via the **Fourier-domain equivalent filter** (FFT → multiply → IFFT)

Also, show that **convolution in space is multiplication in the frequency domain** (Convolution Theorem).

---

## 2. Method

### 2.1 Spatial-domain filtering (convolution)

Let `f[x,y]` be an image and `h[x,y]` be a blur kernel (Gaussian). The blurred image `g[x,y]` is:

\[
g[x,y] = (f * h)[x,y] = \sum_m \sum_n f[m,n] \; h[x-m, y-n]
\]

In this project:
- A **Gaussian** kernel `h` is created (normalized to sum to 1).
- We compute `g` using **2D linear convolution** with zero-padding at boundaries (fill with 0).

---

### 2.2 Fourier-domain filtering (multiplication)

The Convolution Theorem states:

\[
\mathcal{F}\{f * h\} = \mathcal{F}\{f\} \cdot \mathcal{F}\{h\}
\]

Define:
- \(F[u,v] = \mathcal{F}\{f[x,y]\}\)
- \(H[u,v] = \mathcal{F}\{h[x,y]\}\)
- \(G[u,v] = F[u,v]\;H[u,v]\)

Then:
\[
g[x,y] = \mathcal{F}^{-1}\{G[u,v]\} = \mathcal{F}^{-1}\{F[u,v]\;H[u,v]\}
\]

---

## 3. Critical Implementation Detail: Linear vs Circular Convolution

A common pitfall:

- If you compute FFTs at the original image size and multiply them, the result corresponds to **circular convolution**.
- Spatial convolution (with zero-padding boundaries) is **linear convolution**.

To match spatial convolution using FFTs:
1) Zero-pad image and kernel to size:
   \[
   (H + k_h - 1,\; W + k_w - 1)
   \]
2) Multiply FFTs
3) Inverse FFT
4) Crop to the `"same"` region to return to size \(H \times W\)

This ensures the Fourier method computes the same linear convolution as the spatial method.

---

## 4. Results

The script saves:
- `outputs/input.png`
- `outputs/spatial_blur.png`
- `outputs/fourier_blur.png`
- `outputs/abs_diff.png`
- `outputs/comparison_grid.png`
- `outputs/metrics.json`

### 4.1 Visual comparison

Insert figures (placeholders):

**Figure 1: Input**
![Input](../outputs/input.png)

**Figure 2: Spatial blur**
![Spatial Blur](../outputs/spatial_blur.png)

**Figure 3: Fourier blur**
![Fourier Blur](../outputs/fourier_blur.png)

**Figure 4: Absolute difference (normalized)**
![Abs Diff](../outputs/abs_diff.png)

**Figure 5: Comparison grid**
![Comparison Grid](../outputs/comparison_grid.png)

---

### 4.2 Numerical comparison

The script reports:
- **Max absolute difference**
- **RMSE**
- **PSNR**

Expected outcome:
- Differences are near zero (small floating-point error).
- PSNR is very high (often extremely large or infinite when identical within numerical tolerance).

Example interpretation:
- If `max_abs_diff` is ~1e-6 to 1e-4, this indicates the two methods are effectively equivalent.

---

## 5. “Show by example” (typed)

Consider a 1D discrete example (same concept extends to 2D images):

Let:
- \(f = [1, 2, 3]\)
- \(h = [1, 1]\)

Linear convolution:
\[
g[n] = \sum_k f[k] h[n-k]
\Rightarrow g = [1,\; 3,\; 5,\; 3]
\]

Convolution theorem says:
\[
\text{DFT}(g) = \text{DFT}(f)\cdot \text{DFT}(h)
\]
To compute linear convolution via DFT, you must pad both sequences to length \(3+2-1=4\), then multiply DFTs, then inverse DFT. The same padding logic is used in 2D for images.

---

## 6. How to run

```bash
python -m pip install -r requirements.txt
python blur_demo.py --image data/your_image.jpg --ksize 21 --sigma 3.0
```

---

## 7. Working demonstration (video plan)

Record a short screen capture that shows:
1) Running `python blur_demo.py --show`
2) The printed metrics
3) The `outputs/` directory containing images:
   - `comparison_grid.png`
   - `abs_diff.png`
   - `metrics.json`

---

## 8. Conclusion

The experiment confirms:
- Spatial-domain convolution blur matches Fourier-domain multiplication blur
- Convolution in space corresponds exactly to multiplication in frequency
- Proper padding and cropping are required to match **linear** convolution in practice

"""
GNR630 Programming Assignment – Topic T6
=========================================
Add uniform or Gaussian distributed noise to an image.
Smooth using Sigma filter and compare results with simple averaging filter
(same window size) by computing MSE between input image and noise-filtered image.

Author  : Aditya Kumar Agarwal
Roll No : 23B2217
Course  : GNR630 – Digital Image Processing
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from skimage import data, img_as_float, img_as_ubyte
from skimage.color import rgb2gray
from scipy.ndimage import uniform_filter
import os

# ─────────────────────────────────────────────
# 0.  Helper utilities
# ─────────────────────────────────────────────

def add_gaussian_noise(image, sigma=0.08, seed=42):
    """Add zero-mean Gaussian noise with specified sigma."""
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, sigma, image.shape)
    noisy = np.clip(image + noise, 0.0, 1.0)
    return noisy

def add_uniform_noise(image, a=0.15, seed=42):
    """Add uniform noise in range [-a, +a]."""
    rng = np.random.default_rng(seed)
    noise = rng.uniform(-a, a, image.shape)
    noisy = np.clip(image + noise, 0.0, 1.0)
    return noisy

def mse(original, filtered):
    """Mean Squared Error between original and filtered image."""
    return np.mean((original.astype(np.float64) - filtered.astype(np.float64)) ** 2)

def psnr(original, filtered):
    """Peak Signal-to-Noise Ratio (dB)."""
    m = mse(original, filtered)
    if m == 0:
        return float('inf')
    return 10 * np.log10(1.0 / m)

# ─────────────────────────────────────────────
# 1.  Averaging (Mean) Filter
# ─────────────────────────────────────────────

def averaging_filter(image, window_size=5):
    """Simple arithmetic mean filter using scipy uniform_filter."""
    return uniform_filter(image, size=window_size)

# ─────────────────────────────────────────────
# 2.  Sigma Filter
# ─────────────────────────────────────────────

def sigma_filter(image, window_size=5, sigma_factor=1.0):
    """
    Lee's Sigma filter:
    For each pixel, compute the local mean and std in the neighbourhood.
    Accept only those neighbours within [mu - sigma_factor*std, mu + sigma_factor*std]
    and replace the centre pixel with their mean.
    If fewer than 3 accepted neighbours, fall back to the neighbourhood mean.

    Parameters
    ----------
    image       : 2-D float array in [0, 1]
    window_size : odd integer (e.g. 3, 5, 7)
    sigma_factor: multiplier for the acceptance band (default 1.0 → ±1σ)
    """
    half = window_size // 2
    rows, cols = image.shape
    output = np.zeros_like(image)

    # Pad image with reflection to handle borders
    padded = np.pad(image, half, mode='reflect')

    for r in range(rows):
        for c in range(cols):
            neighbourhood = padded[r: r + window_size, c: c + window_size].flatten()
            mu  = neighbourhood.mean()
            std = neighbourhood.std()

            lower = mu - sigma_factor * std
            upper = mu + sigma_factor * std

            accepted = neighbourhood[(neighbourhood >= lower) & (neighbourhood <= upper)]

            if len(accepted) >= 3:
                output[r, c] = accepted.mean()
            else:
                output[r, c] = mu   # fallback: simple mean

    return output


# ─────────────────────────────────────────────
# 3.  Run experiment & generate all figures
# ─────────────────────────────────────────────

def run_experiment(noise_type='gaussian', window_size=5, sigma_factor=1.0,
                   noise_sigma=0.08, noise_uniform_a=0.15,
                   output_dir='/home/claude/figures'):

    os.makedirs(output_dir, exist_ok=True)

    # ── Load image ──────────────────────────────────────────────────────────
    image_color = data.astronaut()           # 512×512 RGB
    image = img_as_float(rgb2gray(image_color))   # grayscale float [0,1]

    # ── Add noise ───────────────────────────────────────────────────────────
    if noise_type == 'gaussian':
        noisy = add_gaussian_noise(image, sigma=noise_sigma)
        noise_label = f"Gaussian (σ={noise_sigma})"
    else:
        noisy = add_uniform_noise(image, a=noise_uniform_a)
        noise_label = f"Uniform (±{noise_uniform_a})"

    # ── Apply filters ────────────────────────────────────────────────────────
    avg_filtered   = averaging_filter(noisy, window_size)
    sigma_filtered = sigma_filter(noisy, window_size, sigma_factor)

    # ── Compute metrics ──────────────────────────────────────────────────────
    mse_noisy  = mse(image, noisy)
    mse_avg    = mse(image, avg_filtered)
    mse_sigma  = mse(image, sigma_filtered)

    psnr_noisy = psnr(image, noisy)
    psnr_avg   = psnr(image, avg_filtered)
    psnr_sigma = psnr(image, sigma_filtered)

    results = {
        'noise_type'    : noise_label,
        'window_size'   : window_size,
        'sigma_factor'  : sigma_factor,
        'mse_noisy'     : mse_noisy,
        'mse_avg'       : mse_avg,
        'mse_sigma'     : mse_sigma,
        'psnr_noisy'    : psnr_noisy,
        'psnr_avg'      : psnr_avg,
        'psnr_sigma'    : psnr_sigma,
        'images'        : {
            'original' : image,
            'noisy'    : noisy,
            'avg'      : avg_filtered,
            'sigma'    : sigma_filtered,
        }
    }

    # ── Figure 1 : Main comparison (2×3 grid) ────────────────────────────────
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle(
        f"GNR630 – T6  |  Noise: {noise_label}  |  Window: {window_size}×{window_size}",
        fontsize=14, fontweight='bold', y=0.98
    )

    panels = [
        (image,          f"Original\n(reference)",                  None),
        (noisy,          f"Noisy Image\nMSE={mse_noisy:.5f}  PSNR={psnr_noisy:.2f} dB", None),
        (noisy - image,  "Noise Pattern\n(Noisy − Original)",        'RdBu'),
        (avg_filtered,   f"Averaging Filter\nMSE={mse_avg:.5f}  PSNR={psnr_avg:.2f} dB",   None),
        (sigma_filtered, f"Sigma Filter\nMSE={mse_sigma:.5f}  PSNR={psnr_sigma:.2f} dB", None),
        (avg_filtered - sigma_filtered,
                         "Difference\n(Avg − Sigma)",                'RdBu'),
    ]
    for ax, (img, title, cmap) in zip(axes.ravel(), panels):
        if cmap:
            ax.imshow(img, cmap=cmap, vmin=-0.2, vmax=0.2)
        else:
            ax.imshow(img, cmap='gray', vmin=0, vmax=1)
        ax.set_title(title, fontsize=10)
        ax.axis('off')

    plt.tight_layout()
    path1 = os.path.join(output_dir, 'fig1_main_comparison.png')
    plt.savefig(path1, dpi=150, bbox_inches='tight')
    plt.close()

    # ── Figure 2 : MSE bar chart ──────────────────────────────────────────────
    fig2, ax2 = plt.subplots(figsize=(7, 5))
    labels  = ['Noisy\n(no filter)', 'Averaging\nFilter', 'Sigma\nFilter']
    values  = [mse_noisy, mse_avg, mse_sigma]
    colours = ['#e74c3c', '#3498db', '#2ecc71']
    bars = ax2.bar(labels, values, color=colours, edgecolor='black', width=0.5)
    for bar, val in zip(bars, values):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.0002,
                 f'{val:.5f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    ax2.set_ylabel('Mean Squared Error (MSE)', fontsize=12)
    ax2.set_title(f'MSE Comparison — {noise_label} noise\nWindow size: {window_size}×{window_size}',
                  fontsize=12, fontweight='bold')
    ax2.set_ylim(0, max(values) * 1.25)
    ax2.grid(axis='y', linestyle='--', alpha=0.5)
    plt.tight_layout()
    path2 = os.path.join(output_dir, 'fig2_mse_bar.png')
    plt.savefig(path2, dpi=150, bbox_inches='tight')
    plt.close()

    # ── Figure 3 : PSNR bar chart ─────────────────────────────────────────────
    fig3, ax3 = plt.subplots(figsize=(7, 5))
    psnr_vals = [psnr_noisy, psnr_avg, psnr_sigma]
    bars3 = ax3.bar(labels, psnr_vals, color=colours, edgecolor='black', width=0.5)
    for bar, val in zip(bars3, psnr_vals):
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
                 f'{val:.2f} dB', ha='center', va='bottom', fontsize=10, fontweight='bold')
    ax3.set_ylabel('PSNR (dB)', fontsize=12)
    ax3.set_title(f'PSNR Comparison — {noise_label} noise\nWindow size: {window_size}×{window_size}',
                  fontsize=12, fontweight='bold')
    ax3.set_ylim(0, max(psnr_vals) * 1.15)
    ax3.grid(axis='y', linestyle='--', alpha=0.5)
    plt.tight_layout()
    path3 = os.path.join(output_dir, 'fig3_psnr_bar.png')
    plt.savefig(path3, dpi=150, bbox_inches='tight')
    plt.close()

    # ── Figure 4 : Window-size sensitivity ───────────────────────────────────
    window_sizes = [3, 5, 7, 9, 11]
    mse_avg_ws   = []
    mse_sig_ws   = []
    for ws in window_sizes:
        mse_avg_ws.append(mse(image, averaging_filter(noisy, ws)))
        mse_sig_ws.append(mse(image, sigma_filter(noisy, ws, sigma_factor)))

    fig4, ax4 = plt.subplots(figsize=(7, 5))
    ax4.plot(window_sizes, mse_avg_ws, 'o-', color='#3498db', linewidth=2,
             markersize=7, label='Averaging Filter')
    ax4.plot(window_sizes, mse_sig_ws, 's-', color='#2ecc71', linewidth=2,
             markersize=7, label='Sigma Filter')
    ax4.set_xlabel('Window Size', fontsize=12)
    ax4.set_ylabel('MSE', fontsize=12)
    ax4.set_title(f'Effect of Window Size on MSE\n({noise_label} noise)', fontsize=12, fontweight='bold')
    ax4.legend(fontsize=11)
    ax4.set_xticks(window_sizes)
    ax4.set_xticklabels([f'{w}×{w}' for w in window_sizes])
    ax4.grid(linestyle='--', alpha=0.5)
    plt.tight_layout()
    path4 = os.path.join(output_dir, 'fig4_window_sensitivity.png')
    plt.savefig(path4, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"\n{'='*60}")
    print(f"  GNR630 Topic T6 – Results Summary")
    print(f"{'='*60}")
    print(f"  Noise Type   : {noise_label}")
    print(f"  Window Size  : {window_size}×{window_size}")
    print(f"  Sigma Factor : {sigma_factor}")
    print(f"{'─'*60}")
    print(f"  {'Metric':<22} {'Noisy':>10} {'Avg Filt':>12} {'Sigma Filt':>12}")
    print(f"  {'─'*56}")
    print(f"  {'MSE':<22} {mse_noisy:>10.5f} {mse_avg:>12.5f} {mse_sigma:>12.5f}")
    print(f"  {'PSNR (dB)':<22} {psnr_noisy:>10.2f} {psnr_avg:>12.2f} {psnr_sigma:>12.2f}")
    print(f"{'='*60}")
    winner = "Sigma Filter" if mse_sigma < mse_avg else "Averaging Filter"
    improvement = abs(mse_avg - mse_sigma) / mse_avg * 100
    print(f"  Winner: {winner}  (MSE improvement: {improvement:.1f}%)")
    print(f"  Figures saved to: {output_dir}")
    print()

    return results, [path1, path2, path3, path4]


# ─────────────────────────────────────────────
# 4.  Entry point – run BOTH noise types
# ─────────────────────────────────────────────

if __name__ == '__main__':
    # Gaussian noise experiment
    res_g, paths_g = run_experiment(
        noise_type='gaussian', window_size=5, sigma_factor=1.0, noise_sigma=0.08
    )
    # Uniform noise experiment  
    res_u, paths_u = run_experiment(
        noise_type='uniform',  window_size=5, sigma_factor=1.0, noise_uniform_a=0.15
    )

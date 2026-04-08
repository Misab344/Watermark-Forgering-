"""
forge.py — Watermark forgery attack implementations.

Three methods, all building on the same insight:
  We have 25 watermarked source images, all carrying the SAME hidden watermark
  message but with DIFFERENT natural image content. Averaging cancels content,
  preserving the watermark signal (Yang et al., NeurIPS 2024).

Methods:
  1. residual_avg  — subtract a neutral gray (128) from the averaged sources
                     to get a centered watermark residual, then inject.
  2. highpass      — estimate host content via Gaussian low-pass per image,
                     subtract to isolate watermark (Kutter & Voloshynovskiy 2000),
                     then average across all 25 sources.
  3. freq_domain   — extract high-frequency components of the averaged source
                     in FFT space and blend into target's frequency representation.
"""

import numpy as np
from PIL import Image
from pathlib import Path
from scipy.ndimage import gaussian_filter


# ─── Helpers ──────────────────────────────────────────────────────────────────

def load_images(paths):
    """Load a list of image paths as float32 numpy arrays, shape (H, W, 3)."""
    return [np.array(Image.open(p).convert("RGB")).astype(np.float32) for p in paths]


def resize_to(arr, target_h, target_w):
    """Resize numpy array (H, W, 3) to (target_h, target_w, 3) using PIL."""
    pil = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    pil = pil.resize((target_w, target_h), Image.BICUBIC)
    return np.array(pil).astype(np.float32)


def save_image(arr, path):
    Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).save(path)


# ─── Method 1: Residual averaging ─────────────────────────────────────────────

def extract_residual_avg(source_arrs):
    """
    Average all watermarked sources. Since the watermark W is the same across
    all images and the host content I_i varies:

        E[I_i + W] = E[I_i] + W ≈ 128 + W   (if sources are diverse natural images)

    So:  watermark_signal ≈ mean(sources) - 128

    Reference: Yang et al. 2024 (NeurIPS) — "Can Simple Averaging Defeat Modern
    Watermarks?" demonstrates that averaging watermarked images is a powerful
    extraction strategy.
    """
    avg = np.mean(source_arrs, axis=0)  # (H, W, 3)
    residual = avg - 128.0              # center around 0
    return residual


def forge_residual_avg(target_arr, source_arrs, alpha=0.25):
    """Inject centered watermark residual into target image."""
    h, w = target_arr.shape[:2]
    sources_resized = [resize_to(s, h, w) for s in source_arrs]
    residual = extract_residual_avg(sources_resized)
    forged = target_arr + alpha * residual
    return np.clip(forged, 0, 255)


# ─── Method 2: High-pass extraction ───────────────────────────────────────────

def extract_highpass(source_arrs, sigma=1.5):
    """
    For each watermarked source, estimate the host content via Gaussian low-pass
    filtering. The high-pass residual (source - lowpass) approximates the embedded
    watermark signal, since most DNN watermarks operate in mid-to-high frequencies.

        wm_estimate_i = src_i - gaussian_lowpass(src_i, sigma)

    Averaging across 25 images cancels high-frequency image noise and further
    isolates the common watermark pattern.

    Reference: Kutter, Voloshynovskiy & Herrigel (SPIE 2000) — "The Watermark
    Copy Attack" — foundational method for blind watermark estimation without
    access to the original unwatermarked host image.
    """
    hp_residuals = []
    for src in source_arrs:
        lowpass = np.stack(
            [gaussian_filter(src[:, :, c], sigma=sigma) for c in range(3)], axis=2
        )
        hp_residuals.append(src - lowpass)

    avg_residual = np.mean(hp_residuals, axis=0)
    return avg_residual


def forge_highpass(target_arr, source_arrs, alpha=0.25, sigma=1.5):
    """Inject high-pass watermark estimate into target image."""
    h, w = target_arr.shape[:2]
    sources_resized = [resize_to(s, h, w) for s in source_arrs]
    residual = extract_highpass(sources_resized, sigma=sigma)
    forged = target_arr + alpha * residual
    return np.clip(forged, 0, 255)


# ─── Method 3: Frequency domain ───────────────────────────────────────────────

def forge_freq_domain(target_arr, source_arrs, alpha=0.25):
    """
    Extract the high-frequency component of the averaged watermarked sources
    in the DFT domain and blend it into the target's frequency representation.

    Many modern watermarking schemes (HiDDeN, RivaGAN, TrustMark) embed
    watermarks distributed across mid-to-high spatial frequencies. Working in
    the frequency domain allows us to:
      1. Separate the watermark-bearing frequencies from the host content
      2. Transfer only those frequencies to the target, preserving its
         low-frequency structure (which drives LPIPS perceptual quality)

    Steps:
      - Compute FFT of averaged sources per channel
      - Compute FFT of target per channel
      - Replace target's high-frequency magnitudes (outside a low-pass radius)
        with a blend of its own and the source's
      - IFFT back to pixel space
    """
    h, w = target_arr.shape[:2]
    sources_resized = [resize_to(s, h, w) for s in source_arrs]
    avg_src = np.mean(sources_resized, axis=0)  # (H, W, 3)

    # Low-pass mask: keep target's own content in the center of the spectrum
    # and blend watermark from source in the high-frequency ring
    cy, cx = h // 2, w // 2
    # Radius covering the lowest 20% of frequencies (content)
    lp_radius = int(min(h, w) * 0.20)

    Y, X = np.ogrid[:h, :w]
    dist = np.sqrt((Y - cy) ** 2 + (X - cx) ** 2)
    lp_mask = (dist <= lp_radius).astype(np.float32)   # 1 inside LP circle
    hp_mask = 1.0 - lp_mask                             # 1 outside = high freq

    forged_channels = []
    for c in range(3):
        tgt_f  = np.fft.fftshift(np.fft.fft2(target_arr[:, :, c]))
        src_f  = np.fft.fftshift(np.fft.fft2(avg_src[:, :, c]))

        # Blend in frequency space: keep target's LP, inject source's HP
        blended_f = tgt_f * lp_mask + (tgt_f * (1 - alpha) + src_f * alpha) * hp_mask

        # Back to pixel space
        channel = np.real(np.fft.ifft2(np.fft.ifftshift(blended_f)))
        forged_channels.append(channel)

    forged = np.stack(forged_channels, axis=2)
    return np.clip(forged, 0, 255)


# ─── Dispatcher ───────────────────────────────────────────────────────────────

METHODS = {
    "residual_avg": forge_residual_avg,
    "highpass":     forge_highpass,
    "freq_domain":  forge_freq_domain,
}


def forge_image(target_arr, source_arrs, method="highpass", alpha=0.25, sigma=1.5):
    """
    Apply watermark forgery attack.

    Args:
        target_arr:  float32 numpy array (H, W, 3) — clean target image
        source_arrs: list of float32 arrays — 25 watermarked source images
        method:      one of "residual_avg", "highpass", "freq_domain"
        alpha:       injection strength [0.0 – 1.0]
        sigma:       Gaussian sigma for highpass method

    Returns:
        uint8 numpy array (H, W, 3) — forged image
    """
    if method == "highpass":
        result = forge_highpass(target_arr, source_arrs, alpha=alpha, sigma=sigma)
    elif method == "residual_avg":
        result = forge_residual_avg(target_arr, source_arrs, alpha=alpha)
    elif method == "freq_domain":
        result = forge_freq_domain(target_arr, source_arrs, alpha=alpha)
    else:
        raise ValueError(f"Unknown method: {method}")

    return result.astype(np.uint8)

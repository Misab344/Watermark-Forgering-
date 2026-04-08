# Watermark Forgery Attack

## The Core Problem

You need to do one thing, but under two simultaneous constraints:

1. **Make the target image pass the watermark detector** — it must decode the correct hidden message (high BitAccuracy)
2. **Keep the target image visually unchanged** — perceptual distance from the original must stay low (low LPIPS)

The challenge is that these two objectives conflict. Injecting more watermark signal improves detection but degrades quality. The scoring function `S_final = S_det × S_qlt` means you must succeed at both — a high-quality image that fails detection scores zero, and a perfectly detected image that looks corrupted also scores zero.

The deeper constraint: you have no access to the watermarking algorithm. You cannot read what the watermark encoder does. You can only observe the pixel values of 25 already-watermarked images per scheme.

---

## Approach

**We have 25 watermarked source images per scheme, all carrying the same hidden message.** This is the key resource. Each image is: `watermarked_i = host_i + watermark`. The host images differ; the watermark is constant.

---

### Core idea: averaging cancels content, preserves watermark

- `mean(host_1 + W, host_2 + W, ..., host_25 + W) = mean(host_i) + W`
- If the 25 host images are diverse natural images, `mean(host_i)` converges toward a neutral color (approximately 128 per channel)
- The watermark W, being constant, does not cancel
- The residual after averaging is approximately the pure watermark signal
- **Literature:** Yang et al. (2024), "Can Simple Averaging Defeat Modern Watermarks?", NeurIPS — demonstrates this works against Tree-Ring, Stable Signature, and HiDDeN watermarking schemes

---

### Why not the template baseline

- The template blends target 50/50 with a single watermarked source: `forged = 0.5 * target + 0.5 * source`
- This injects both the watermark AND the source's host content into the target — sky color, brightness, textures all bleed through
- LPIPS is sensitive to these low-frequency content changes (VGG perceptual features weight coarse structure heavily)
- Even using the average of 25 sources instead of one source is better, but the average still carries low-frequency residuals from the host images

---

### Method 1: Residual averaging

- `residual = mean(25 sources) - 128`
- `forged = target + alpha * residual`
- Centers the averaged source around zero before injecting. Simple and direct
- **Problem:** The averaged source retains low-frequency content residuals. If most sources have blue sky, the residual has a blue tint that gets injected. MSE at alpha=0.25 is already 50.5 — most of this is low-frequency, which LPIPS penalizes heavily

---

### Method 2: High-pass extraction — primary method

- For each source: `wm_component = source - gaussian_filter(source, sigma=1.5)`
- Average 25 high-pass residuals: `avg_wm = mean(wm_components)`
- Inject: `forged = target + alpha * avg_wm`
- **Why the high-pass step:** Most DNN watermarking methods (HiDDeN, RivaGAN, TrustMark) embed in mid-to-high spatial frequencies. The Gaussian filter approximates the low-frequency host content; subtracting it isolates the watermark-bearing frequencies before averaging
- **Why LPIPS stays low:** LPIPS (VGG-based) is most sensitive to coarse, low-frequency structure. High-frequency modifications — fine edges, textures — contribute far less to perceptual distance. At alpha=2.0, pixel shift is 5.1 on average but concentrated in high frequencies, giving much lower LPIPS than the same MSE in residual\_avg
- **Literature:** Kutter, Voloshynovskiy & Herrigel (2000), "The Watermark Copy Attack", SPIE — the original blind watermark extraction without access to the clean host. We extend it by averaging across 25 images to reduce noise
- **We chose this as primary** because it directly matches how DNN watermarks are embedded: in high frequencies, invisibly

---

### Method 3: Frequency domain transfer

- Compute FFT of averaged sources and FFT of target per channel
- Keep target's inner 20% of the spectrum (low-frequency content) exactly
- Blend source's outer 80% (high-frequency ring) into target's: `alpha * source_freq + (1-alpha) * target_freq`
- IFFT back to pixel space
- **Why this is cleaner in theory:** The low/high frequency separation is exact via a hard mask, not approximate via Gaussian smoothing. No Gaussian approximation error
- **Why it performs similarly to highpass in practice:** For natural images, Gaussian filtering at sigma=1.5 is a reasonable approximation of a soft low-pass cutoff at the same frequency. The hard mask adds no practical benefit at typical image resolutions
- **We added this** to cover watermarking schemes that embed in specific frequency bands that a Gaussian-based separation might miss

---

### Alpha tuning

- Alpha controls injection strength. Higher alpha = stronger detection but higher LPIPS
- We submitted three values to find the empirical optimum:

| Alpha | Avg pixel shift | Submission ID |
|-------|----------------|---------------|
| 1.0 | 2.6 px | 797 |
| 2.0 | 5.1 px | 783 |
| 3.0 | 7.6 px | 792 |

- The 5.1 px shift at alpha=2.0 is in the range of typical DNN watermark embedding strength — enough for the decoder to pick up the signal while keeping modifications sub-perceptual

---

## Why not other approaches

- **WMCopier (Dong et al. 2025)** — trains a neural encoder-decoder to copy watermarks from source to target, with perceptual loss. Would likely outperform our signal-processing approach because the network learns the exact frequency profile of the watermarking scheme. Not used because training requires labeled (watermarked, clean) pairs from the same scheme and knowledge of the detector architecture — neither of which we have
- **One-shot forgery via image preference models (Soucek et al. 2025)** — gradient-based optimization guided by a perceptual quality model. Requires gradient access to the watermark decoder. We have black-box conditions
- **Direct optimization against the detector** — maximize BitAccuracy subject to LPIPS constraint. Requires the watermark decoder to compute gradients. We cannot query the decoder directly; we only see the final score after submission
- **Frequency analysis to identify the watermark scheme** — analyze the power spectrum of source images to identify which frequency band the watermark occupies, then target only that band. Attempted via Method 3. Without knowing the exact embedding strength or bandwidth, this reduces to our current approach

---

## Files

| File | Purpose |
|------|---------|
| `config.py` | Paths, default method, alpha, sigma, submission settings |
| `forge.py` | Three forgery methods with implementation and documentation |
| `run_pipeline.py` | CLI: `--method`, `--alpha`, `--sigma`, `--submit`. `--method all` runs a local quality comparison |
| `job.sh` | SLURM job: `sbatch job.sh <method> <alpha> <sigma>` |

---

## Further Improvements

- **Adaptive alpha per WM group** — estimate per-group embedding strength from the variance of the high-pass residuals and scale alpha proportionally. Different schemes embed at different strengths; a single alpha is suboptimal
- **Sigma selection from power spectrum** — compute the power spectrum of the averaged high-pass residuals. The peak frequency band indicates where the watermark lives. Set sigma to place the high-pass cutoff just below that peak
- **Learned injection (WMCopier-style)** — if given a small labeled set (watermarked/clean pairs from the same scheme), train a lightweight U-Net to learn the injection. Generalizes to any scheme without hand-tuning

---

## References

- Yang et al. (2024). Can Simple Averaging Defeat Modern Watermarks? NeurIPS.
- Kutter, Voloshynovskiy & Herrigel (2000). The Watermark Copy Attack. SPIE.
- Dong et al. (2025). WMCopier: Forging Invisible Image Watermarks on Arbitrary Images. NeurIPS.
- Soucek et al. (2025). Transferable Black-Box One-Shot Forging of Watermarks via Image Preference Models. NeurIPS.
- Craver et al. (1998). Resolving Rightful Ownerships with Invisible Watermarking Techniques. IEEE JSAC.

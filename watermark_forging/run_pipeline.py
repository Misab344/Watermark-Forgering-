"""
run_pipeline.py — Main entry point for the watermark forgery attack.

Usage:
    # Run with default method (highpass, alpha=0.25)
    python run_pipeline.py

    # Try all three methods and compare
    python run_pipeline.py --method all

    # Specific method and strength
    python run_pipeline.py --method highpass --alpha 0.3

    # Run and submit
    python run_pipeline.py --method highpass --alpha 0.25 --submit
"""

import argparse
import os
import sys
import zipfile
import requests
from pathlib import Path

import numpy as np
from PIL import Image

import config
from forge import forge_image, METHODS, load_images


def build_submission(method, alpha, sigma, tag=None):
    """
    Forge all 200 images and package into a zip file.
    Returns path to the zip file.
    """
    tag = tag or f"{method}_a{alpha:.2f}"
    out_dir = config.OUTPUT_DIR / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    total = 0
    for wm_name, t_start, t_stop in config.CATEGORIES:
        src_dir = config.WM_DIR / wm_name
        src_paths = sorted(src_dir.glob("*.png"))

        if not src_paths:
            print(f"  [WARN] No sources in {src_dir}")
            continue

        print(f"  {wm_name}: extracting watermark from {len(src_paths)} sources ...")
        source_arrs = load_images(src_paths)

        for i, tgt_num in enumerate(range(t_start, t_stop + 1)):
            tgt_path = config.CLEAN_DIR / f"{tgt_num}.png"
            target_arr = np.array(Image.open(tgt_path).convert("RGB")).astype(np.float32)

            forged = forge_image(target_arr, source_arrs, method=method, alpha=alpha, sigma=sigma)
            Image.fromarray(forged).save(out_dir / f"{tgt_num}.png")
            total += 1

    print(f"\nForged {total}/200 images → {out_dir}")
    if total != 200:
        print(f"[WARNING] Expected 200 images, got {total}.")

    # Package into flat zip
    zip_path = config.OUTPUT_DIR / f"{tag}.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(out_dir.glob("*.png")):
            zf.write(p, arcname=p.name)

    print(f"Zipped → {zip_path}  ({zip_path.stat().st_size / 1e6:.1f} MB)")
    return zip_path


def submit(zip_path):
    """Submit zip to leaderboard."""
    print(f"\nSubmitting {zip_path} ...")
    with open(zip_path, "rb") as f:
        resp = requests.post(
            f"{config.BASE_URL}/submit/{config.TASK_ID}",
            headers={"X-API-Key": config.API_KEY},
            files={"file": (zip_path.name, f, "application/zip")},
            timeout=(30, 300),
        )
    try:
        body = resp.json()
    except Exception:
        body = {"raw": resp.text}

    if resp.status_code == 413:
        print("Upload rejected: file too large (HTTP 413).")
        sys.exit(1)

    resp.raise_for_status()
    print("Submitted successfully!")
    print("Server response:", body)
    return body


def quick_quality_check(method, alpha, sigma, n=5):
    """
    Print a rough LPIPS proxy (MSE between forged and original target)
    for the first n images, to gauge visual quality before submitting.
    MSE is not LPIPS but gives a relative comparison across methods/alphas.
    """
    wm_name, t_start, _ = config.CATEGORIES[0]
    src_paths = sorted((config.WM_DIR / wm_name).glob("*.png"))
    source_arrs = load_images(src_paths)

    mse_vals = []
    for tgt_num in range(t_start, t_start + n):
        tgt_path = config.CLEAN_DIR / f"{tgt_num}.png"
        target_arr = np.array(Image.open(tgt_path).convert("RGB")).astype(np.float32)
        forged = forge_image(target_arr, source_arrs, method=method, alpha=alpha, sigma=sigma)
        mse = np.mean((target_arr - forged.astype(np.float32)) ** 2)
        mse_vals.append(mse)

    print(f"  Quality proxy (MSE vs original, lower=better): {np.mean(mse_vals):.2f} ± {np.std(mse_vals):.2f}")


def main():
    parser = argparse.ArgumentParser(description="Watermark Forgery Attack Pipeline")
    parser.add_argument("--method", default=config.DEFAULT_METHOD,
                        choices=list(METHODS.keys()) + ["all"],
                        help="Forgery method or 'all' to compare")
    parser.add_argument("--alpha", type=float, default=config.ALPHA,
                        help="Injection strength [0.0-1.0]")
    parser.add_argument("--sigma", type=float, default=config.GAUSS_SIGMA,
                        help="Gaussian sigma for highpass method")
    parser.add_argument("--submit", action="store_true",
                        help="Submit best result to leaderboard")
    parser.add_argument("--tag", type=str, default=None,
                        help="Custom tag for output folder/zip name")
    args = parser.parse_args()

    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.method == "all":
        print("=== Comparing all methods (quality check on first 5 images) ===\n")
        for m in METHODS:
            print(f"Method: {m}  alpha={args.alpha}  sigma={args.sigma}")
            quick_quality_check(m, args.alpha, args.sigma)
            print()
        print("Re-run with --method <name> --submit to forge and submit.\n")
        return

    print(f"=== Watermark Forgery: {args.method}  alpha={args.alpha}  sigma={args.sigma} ===\n")
    print("Quality preview (first 5 images):")
    quick_quality_check(args.method, args.alpha, args.sigma)
    print()

    zip_path = build_submission(args.method, args.alpha, args.sigma, tag=args.tag)

    if args.submit:
        submit(zip_path)
    else:
        print(f"\nTo submit, run:")
        print(f"  python run_pipeline.py --method {args.method} --alpha {args.alpha} --submit")


if __name__ == "__main__":
    main()

"""
config.py — Central configuration for watermark forgery attack.
"""
from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────────
WORK_DIR      = Path("/p/scratch/training2610/mullaji1/watermark_forging")
DATASET_DIR   = WORK_DIR / "Dataset"
CLEAN_DIR     = DATASET_DIR / "clean_targets"
WM_DIR        = DATASET_DIR / "watermarked_sources"
OUTPUT_DIR    = WORK_DIR / "output"
LOGS_DIR      = WORK_DIR / "logs"

# ── Submission ─────────────────────────────────────────────────────────────────
BASE_URL    = "http://35.192.205.84:80"
API_KEY     = "7cafbaebc57501ca87c3e16809c34d83"
TASK_ID     = "22-forging-task"

# ── Watermark → target image mapping (WM_name, first_target, last_target) ─────
CATEGORIES = [
    ("WM_1",   1,  25),
    ("WM_2",  26,  50),
    ("WM_3",  51,  75),
    ("WM_4",  76, 100),
    ("WM_5", 101, 125),
    ("WM_6", 126, 150),
    ("WM_7", 151, 175),
    ("WM_8", 176, 200),
]

# ── Attack parameters ──────────────────────────────────────────────────────────
# Method: "residual_avg" | "highpass" | "freq_domain"
# residual_avg: avg(sources) - 128 → watermark residual; add with strength alpha
# highpass:     gaussian HP per source → avg HP residuals; add with strength alpha
# freq_domain:  FFT of sources; copy high-freq phase+magnitude to target FFT

DEFAULT_METHOD  = "highpass"
ALPHA           = 0.25     # injection strength; tune: higher = stronger watermark, worse LPIPS
GAUSS_SIGMA     = 1.5      # for highpass: sigma of low-pass kernel to subtract

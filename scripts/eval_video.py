"""
Video Quality Evaluation: PSNR & SSIM
AIAA 3201 - Introduction to Computer Vision, Spring 2026

Supports both video files (.mp4) and frame folders as input.

Usage:
  # 视频文件对比
  python scripts/eval_video.py \
      --pred results/bmx_part2_gtmask.mp4 \
      --gt   data/Project3/bmx-trees

  # 同时跑多个场景
  python scripts/eval_video.py \
      --pred results/bmx_part2_gtmask.mp4 \
      --gt   data/Project3/bmx-trees \
      --label "bmx Part2 GT+ProPainter"

  # 批量评估所有结果
  python scripts/eval_video.py --batch
"""

import cv2
import numpy as np
import argparse
import os
from pathlib import Path
from typing import List, Tuple


# ──────────────────────────────────────────────
# Frame loading
# ──────────────────────────────────────────────

def load_frames(source: str) -> List[np.ndarray]:
    """
    Load frames from either:
      - a video file (.mp4 / .avi)
      - a folder of jpg/png images
    Returns list of BGR frames.
    """
    p = Path(source).resolve()
    if not p.exists():
        raise FileNotFoundError(f"Not found: {source}")

    if p.is_dir():
        paths = sorted(
            [f for f in p.iterdir()
             if f.suffix.lower() in (".jpg", ".jpeg", ".png")],
            key=lambda f: f.name
        )
        if not paths:
            raise FileNotFoundError(f"No images in: {p}")
        frames = []
        for fp in paths:
            img = cv2.imread(str(fp))
            if img is not None:
                frames.append(img)
        return frames

    else:  # video file
        cap = cv2.VideoCapture(str(p))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {p}")
        frames = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)
        cap.release()
        return frames


# ──────────────────────────────────────────────
# Metrics
# ──────────────────────────────────────────────

def compute_psnr(pred: np.ndarray, gt: np.ndarray) -> float:
    if pred.shape != gt.shape:
        gt = cv2.resize(gt, (pred.shape[1], pred.shape[0]))
    mse = np.mean((pred.astype(np.float64) - gt.astype(np.float64)) ** 2)
    if mse == 0:
        return float("inf")
    return 20.0 * np.log10(255.0 / np.sqrt(mse))


def compute_ssim(pred: np.ndarray, gt: np.ndarray) -> float:
    if pred.shape != gt.shape:
        gt = cv2.resize(gt, (pred.shape[1], pred.shape[0]))
    try:
        from skimage.metrics import structural_similarity
        return structural_similarity(pred, gt, channel_axis=2, data_range=255)
    except ImportError:
        # 手动实现单通道SSIM取平均
        scores = []
        C1, C2 = 6.5025, 58.5225
        for c in range(pred.shape[2]):
            p = pred[:, :, c].astype(np.float64)
            g = gt[:, :, c].astype(np.float64)
            k = cv2.getGaussianKernel(11, 1.5)
            kernel = k @ k.T
            mu1 = cv2.filter2D(p, -1, kernel)
            mu2 = cv2.filter2D(g, -1, kernel)
            s1  = cv2.filter2D(p*p, -1, kernel) - mu1**2
            s2  = cv2.filter2D(g*g, -1, kernel) - mu2**2
            s12 = cv2.filter2D(p*g, -1, kernel) - mu1*mu2
            num = (2*mu1*mu2 + C1) * (2*s12 + C2)
            den = (mu1**2 + mu2**2 + C1) * (s1 + s2 + C2)
            scores.append(float((num/den).mean()))
        return float(np.mean(scores))


# ──────────────────────────────────────────────
# Main evaluation
# ──────────────────────────────────────────────

def evaluate(pred_source: str, gt_source: str,
             label: str = "") -> dict:
    print(f"\n{'='*55}")
    print(f"  {label or 'Evaluation'}")
    print(f"  pred : {pred_source}")
    print(f"  gt   : {gt_source}")
    print(f"{'='*55}")

    print("  Loading pred frames ...", end=" ", flush=True)
    pred_frames = load_frames(pred_source)
    print(f"{len(pred_frames)} frames")

    print("  Loading GT frames   ...", end=" ", flush=True)
    gt_frames = load_frames(gt_source)
    print(f"{len(gt_frames)} frames")

    n = min(len(pred_frames), len(gt_frames))
    if len(pred_frames) != len(gt_frames):
        print(f"  [WARN] Frame count mismatch, using first {n} frames")

    psnrs, ssims = [], []
    for i, (pred, gt) in enumerate(zip(pred_frames[:n], gt_frames[:n])):
        psnr = compute_psnr(pred, gt)
        s    = compute_ssim(pred, gt)
        if np.isfinite(psnr):
            psnrs.append(psnr)
        ssims.append(s)

    result = {
        "label":     label,
        "n_frames":  n,
        "PSNR_mean": round(float(np.mean(psnrs)), 3) if psnrs else 0.0,
        "PSNR_std":  round(float(np.std(psnrs)),  3) if psnrs else 0.0,
        "SSIM_mean": round(float(np.mean(ssims)), 4),
        "SSIM_std":  round(float(np.std(ssims)),  4),
    }

    print(f"\n  Frames evaluated : {n}")
    print(f"  PSNR             : {result['PSNR_mean']:.3f} ± {result['PSNR_std']:.3f} dB")
    print(f"  SSIM             : {result['SSIM_mean']:.4f} ± {result['SSIM_std']:.4f}")
    print(f"{'='*55}")
    return result


# ──────────────────────────────────────────────
# Batch mode: evaluate all results at once
# ──────────────────────────────────────────────

def batch_evaluate():
    """
    Evaluate all standard result videos against GT frames.
    Edit the JOBS list to match your actual file paths.
    """
    JOBS = [
        # (pred,                                gt_frames_dir,                    label)
        ("results/bmx_part1.mp4",
         "data/Project3/bmx-trees",
         "bmx   | Part1 | YOLOv8+temporal"),

        ("results/tennis_part1.mp4",
         "data/Project3/tennis",
         "tennis| Part1 | YOLOv8+temporal"),

        ("results/bmx_part2_gtmask.mp4",
         "data/Project3/bmx-trees",
         "bmx   | Part2 | GT mask + ProPainter"),

        ("results/tennis_part2_gtmask.mp4",
         "data/Project3/tennis",
         "tennis| Part2 | GT mask + ProPainter"),

        ("results/bmx_part2_sam2.mp4",
         "data/Project3/bmx-trees",
         "bmx   | Part2 | SAM2 + ProPainter"),

        ("results/tennis_part2_sam2.mp4",
         "data/Project3/tennis",
         "tennis| Part2 | SAM2 + ProPainter"),
    ]

    all_results = []
    for pred, gt, label in JOBS:
        if not Path(pred).exists():
            print(f"[SKIP] Not found: {pred}")
            continue
        if not Path(gt).exists():
            print(f"[SKIP] GT not found: {gt}")
            continue
        r = evaluate(pred, gt, label)
        all_results.append(r)

    # Print summary table
    print("\n")
    print("=" * 70)
    print(f"  {'Method':<40} {'PSNR':>8} {'SSIM':>8}")
    print("=" * 70)
    for r in all_results:
        print(f"  {r['label']:<40} {r['PSNR_mean']:>8.3f} {r['SSIM_mean']:>8.4f}")
    print("=" * 70)


# ──────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────

if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="Video quality evaluation: PSNR & SSIM\n"
                    "  Accepts video files (.mp4) or frame folders as input.")
    p.add_argument("--pred",  default=None,
                   help="Predicted video or frame folder")
    p.add_argument("--gt",    default=None,
                   help="GT video or frame folder")
    p.add_argument("--label", default="",
                   help="Label for this evaluation (optional)")
    p.add_argument("--batch", action="store_true",
                   help="Run batch evaluation on all standard result files")
    args = p.parse_args()

    if args.batch:
        batch_evaluate()
    elif args.pred and args.gt:
        evaluate(args.pred, args.gt, args.label)
    else:
        p.print_help()

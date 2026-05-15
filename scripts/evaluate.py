"""
Evaluation Metrics for AIAA 3201 Project 3
==========================================
Implements:
  - Mask Quality:  J_M (IoU mean) and J_R (IoU recall) as per VGGT4D paper
  - Video Quality: PSNR and SSIM as per ProPainter paper

Usage:
  # Mask quality (against GT masks from DAVIS):
  python evaluate.py --mode mask \\
      --pred_masks /path/to/pred_masks \\
      --gt_masks   /path/to/gt_masks

  # Video quality (against GT clean frames):
  python evaluate.py --mode video \\
      --pred_frames /path/to/restored_frames \\
      --gt_frames   /path/to/gt_frames

  # Both at once:
  python evaluate.py --mode all \\
      --pred_masks  pred_masks/ --gt_masks  gt_masks/ \\
      --pred_frames pred_frames/ --gt_frames gt_frames/
"""

import os
import cv2
import numpy as np
import argparse
from pathlib import Path
from typing import List, Tuple, Dict


# ──────────────────────────────────────────────────────────────────
# Mask Quality Metrics (J_M and J_R)
# ──────────────────────────────────────────────────────────────────

def compute_iou(pred: np.ndarray, gt: np.ndarray) -> float:
    """Compute Intersection-over-Union between two binary masks."""
    pred_bin = (pred > 0).astype(bool)
    gt_bin   = (gt   > 0).astype(bool)
    intersection = (pred_bin & gt_bin).sum()
    union        = (pred_bin | gt_bin).sum()
    if union == 0:
        return 1.0 if intersection == 0 else 0.0
    return float(intersection) / float(union)


def compute_J_metrics(pred_masks: List[np.ndarray],
                       gt_masks:   List[np.ndarray],
                       recall_threshold: float = 0.5
                       ) -> Dict[str, float]:
    """
    Compute J_M (mean IoU) and J_R (recall IoU) over a sequence of masks.

    J_M = mean per-frame IoU across all frames.
    J_R = fraction of frames where IoU > recall_threshold.

    Reference: VGGT4D paper evaluation protocol (DAVIS benchmark).
    """
    assert len(pred_masks) == len(gt_masks), \
        f"Frame count mismatch: pred={len(pred_masks)}, gt={len(gt_masks)}"

    ious = [compute_iou(p, g) for p, g in zip(pred_masks, gt_masks)]
    J_M  = float(np.mean(ious))
    J_R  = float(np.mean([iou > recall_threshold for iou in ious]))

    return {
        "J_M":   round(J_M,  4),
        "J_R":   round(J_R,  4),
        "iou_per_frame": ious,
        "n_frames": len(ious),
    }


# ──────────────────────────────────────────────────────────────────
# Video Quality Metrics (PSNR and SSIM)
# ──────────────────────────────────────────────────────────────────

def compute_psnr(pred: np.ndarray, gt: np.ndarray,
                 max_val: float = 255.0) -> float:
    """Peak Signal-to-Noise Ratio (dB)."""
    mse = np.mean((pred.astype(np.float64) - gt.astype(np.float64)) ** 2)
    if mse == 0:
        return float("inf")
    return 20.0 * np.log10(max_val) - 10.0 * np.log10(mse)


def compute_ssim(pred: np.ndarray, gt: np.ndarray,
                 win_size: int = 11, C1: float = 6.5025,
                 C2: float = 58.5225) -> float:
    """
    Structural Similarity Index (SSIM).
    Computed per-channel and averaged (if color image).
    Reference implementation matching ProPainter paper.
    """
    try:
        from skimage.metrics import structural_similarity as sk_ssim
        if pred.ndim == 3:
            return sk_ssim(pred, gt, channel_axis=-1,
                           data_range=255, win_size=win_size)
        else:
            return sk_ssim(pred, gt, data_range=255, win_size=win_size)
    except ImportError:
        # Fallback: manual single-channel SSIM
        return _manual_ssim(pred, gt, win_size, C1, C2)


def _manual_ssim(pred: np.ndarray, gt: np.ndarray,
                 win_size: int = 11, C1: float = 6.5025,
                 C2: float = 58.5225) -> float:
    """Fallback SSIM without scikit-image."""
    p = pred.astype(np.float64)
    g = gt.astype(np.float64)
    if p.ndim == 3:
        scores = [_manual_ssim(p[..., c], g[..., c]) for c in range(p.shape[2])]
        return float(np.mean(scores))
    kernel = cv2.getGaussianKernel(win_size, 1.5)
    kernel = kernel @ kernel.T
    mu1 = cv2.filter2D(p, -1, kernel)
    mu2 = cv2.filter2D(g, -1, kernel)
    mu1_sq, mu2_sq, mu1_mu2 = mu1**2, mu2**2, mu1*mu2
    sigma1_sq = cv2.filter2D(p**2, -1, kernel) - mu1_sq
    sigma2_sq = cv2.filter2D(g**2, -1, kernel) - mu2_sq
    sigma12   = cv2.filter2D(p*g,  -1, kernel) - mu1_mu2
    ssim_map  = ((2*mu1_mu2 + C1) * (2*sigma12 + C2)) / \
                ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    return float(ssim_map.mean())


def compute_video_metrics(pred_frames: List[np.ndarray],
                           gt_frames:   List[np.ndarray]
                           ) -> Dict[str, float]:
    """
    Compute PSNR and SSIM over all frames.
    Optionally pass in a mask to evaluate only the inpainted region.
    """
    assert len(pred_frames) == len(gt_frames)

    psnrs, ssims = [], []
    for p, g in zip(pred_frames, gt_frames):
        # Resize if shapes differ
        if p.shape != g.shape:
            p = cv2.resize(p, (g.shape[1], g.shape[0]))
        psnrs.append(compute_psnr(p, g))
        ssims.append(compute_ssim(p, g))

    finite_psnrs = [v for v in psnrs if np.isfinite(v)]
    return {
        "PSNR_mean":  round(float(np.mean(finite_psnrs)), 3) if finite_psnrs else 0.0,
        "PSNR_std":   round(float(np.std(finite_psnrs)),  3) if finite_psnrs else 0.0,
        "SSIM_mean":  round(float(np.mean(ssims)), 4),
        "SSIM_std":   round(float(np.std(ssims)),  4),
        "n_frames":   len(psnrs),
    }


# ──────────────────────────────────────────────────────────────────
# I/O helpers
# ──────────────────────────────────────────────────────────────────

def load_images_from_dir(directory: str,
                          grayscale: bool = False) -> List[np.ndarray]:
    exts = ("*.jpg", "*.jpeg", "*.png")
    paths = []
    for ext in exts:
        paths.extend(sorted(Path(directory).glob(ext)))
    imgs = []
    for p in paths:
        flag = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
        img = cv2.imread(str(p), flag)
        if img is not None:
            imgs.append(img)
    return imgs


def print_results_table(results: Dict[str, float], title: str = "Results"):
    print(f"\n{'='*50}")
    print(f"  {title}")
    print(f"{'='*50}")
    for k, v in results.items():
        if not isinstance(v, list):
            print(f"  {k:<20}: {v}")
    print(f"{'='*50}\n")


# ──────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Evaluation Metrics")
    p.add_argument("--mode", choices=["mask", "video", "all"], required=True)
    p.add_argument("--pred_masks",  default=None)
    p.add_argument("--gt_masks",    default=None)
    p.add_argument("--pred_frames", default=None)
    p.add_argument("--gt_frames",   default=None)
    p.add_argument("--recall_threshold", type=float, default=0.5)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.mode in ("mask", "all"):
        assert args.pred_masks and args.gt_masks, \
            "--pred_masks and --gt_masks required for mask evaluation"
        pred_masks = load_images_from_dir(args.pred_masks, grayscale=True)
        gt_masks   = load_images_from_dir(args.gt_masks,   grayscale=True)
        mask_results = compute_J_metrics(pred_masks, gt_masks,
                                          args.recall_threshold)
        print_results_table(mask_results, "Mask Quality (J_M / J_R)")

    if args.mode in ("video", "all"):
        assert args.pred_frames and args.gt_frames, \
            "--pred_frames and --gt_frames required for video evaluation"
        pred_frames = load_images_from_dir(args.pred_frames)
        gt_frames   = load_images_from_dir(args.gt_frames)
        video_results = compute_video_metrics(pred_frames, gt_frames)
        print_results_table(video_results, "Video Quality (PSNR / SSIM)")

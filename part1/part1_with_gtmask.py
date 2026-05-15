"""
Part 1 (GT-mask mode): Hand-crafted Inpainting using provided GT masks
AIAA 3201 - Introduction to Computer Vision, Spring 2026

直接使用 GT mask（bmx-trees_mask / tennis_mask），跳过检测步骤，
专注验证时序背景传播 + cv2.inpaint 的修复效果。

Usage:
  python part1/part1_with_gtmask.py \
      --frames data/Project3/bmx-trees \
      --masks  data/Project3/bmx-trees_mask \
      --output results/bmx_part1_gtmask.mp4

  python part1/part1_with_gtmask.py \
      --frames data/Project3/tennis \
      --masks  data/Project3/tennis_mask \
      --output results/tennis_part1_gtmask.mp4
"""

import cv2
import numpy as np
import argparse
import os
from pathlib import Path
from typing import List, Tuple, Optional


# ──────────────────────────────────────────────
# I/O helpers
# ──────────────────────────────────────────────

def load_sorted_images(folder: str, grayscale: bool = False) -> List[Tuple[str, np.ndarray]]:
    folder = Path(folder).resolve()
    if not folder.exists():
        raise FileNotFoundError(f"Folder not found: {folder}")
    paths = sorted(
        [f for f in folder.iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png")],
        key=lambda f: f.name
    )
    if not paths:
        raise FileNotFoundError(f"No images in: {folder}")
    flag = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
    result = []
    for p in paths:
        img = cv2.imread(str(p), flag)
        if img is None:
            raise RuntimeError(f"Cannot read: {p}")
        result.append((str(p), img))
    print(f"[INFO] Loaded {len(result)} images from {folder}")
    return result


# ──────────────────────────────────────────────
# Mask post-processing
# ──────────────────────────────────────────────

def dilate_mask(mask: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    """Lightly dilate to cover mask boundary artifacts."""
    if kernel_size <= 1:
        return mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    return cv2.dilate(mask, kernel)


# ──────────────────────────────────────────────
# Temporal background buffer
# ──────────────────────────────────────────────

class TemporalBackgroundBuffer:
    """
    Ring buffer storing recent frames' pixel values at unmasked locations.
    For each masked pixel, we first try to borrow from the most recent
    clean frame at that location, then fall back to cv2.inpaint.
    """
    def __init__(self, height: int, width: int, buffer_size: int = 30):
        self.h, self.w, self.buf = height, width, buffer_size
        self.frames = np.zeros((buffer_size, height, width, 3), dtype=np.uint8)
        self.valid  = np.zeros((buffer_size, height, width), dtype=bool)
        self.idx    = 0

    def update(self, frame: np.ndarray, mask: np.ndarray):
        """Store frame; mark pixels NOT in mask as valid background."""
        s = self.idx % self.buf
        self.frames[s] = frame
        self.valid[s]  = (mask == 0)
        self.idx += 1

    def inpaint(self, frame: np.ndarray, mask: np.ndarray) -> np.ndarray:
        result    = frame.copy()
        mask_bool = mask.astype(bool)
        if not mask_bool.any():
            return result

        ys, xs = np.where(mask_bool)
        filled = np.zeros(mask_bool.shape, dtype=bool)

        # Search from most recent → oldest
        for offset in range(1, min(self.idx, self.buf) + 1):
            slot = (self.idx - offset) % self.buf
            can  = self.valid[slot][ys, xs] & ~filled[ys, xs]
            if can.any():
                result[ys[can], xs[can]] = self.frames[slot][ys[can], xs[can]]
                filled[ys[can], xs[can]] = True
            if filled.all():
                break

        # Spatial fallback for pixels never seen clean
        remaining = (mask_bool & ~filled).astype(np.uint8) * 255
        if remaining.any():
            result = cv2.inpaint(result, remaining,
                                 inpaintRadius=5, flags=cv2.INPAINT_TELEA)
        return result


# ──────────────────────────────────────────────
# Main pipeline
# ──────────────────────────────────────────────

def run(frames_dir: str, masks_dir: str, output_path: str,
        dilation: int = 5,
        buffer_size: int = 30,
        fps: float = 24.0,
        save_inpainted_frames: bool = False):

    frames = load_sorted_images(frames_dir, grayscale=False)
    masks  = load_sorted_images(masks_dir,  grayscale=True)

    assert len(frames) == len(masks), \
        f"Frame count mismatch: {len(frames)} frames vs {len(masks)} masks"

    H, W = frames[0][1].shape[:2]
    os.makedirs(str(Path(output_path).parent), exist_ok=True)

    writer = cv2.VideoWriter(output_path,
                             cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (W, H))
    if not writer.isOpened():
        raise RuntimeError(f"Cannot open VideoWriter: {output_path}")

    if save_inpainted_frames:
        frame_out_dir = Path(output_path).parent / \
                        f"inpainted_frames_{Path(frames_dir).name}"
        frame_out_dir.mkdir(parents=True, exist_ok=True)

    tb = TemporalBackgroundBuffer(H, W, buffer_size)
    total = len(frames)

    print(f"[INFO] Running inpainting on {total} frames ({W}x{H}) ...")

    for i, ((fp, frame), (mp, mask_raw)) in enumerate(zip(frames, masks)):

        # Binarize GT mask  (GT is 0/255, ensure binary 0/1)
        mask_bin = (mask_raw > 127).astype(np.uint8)

        # Optional: light dilation to widen hole slightly
        if dilation > 0:
            mask_bin = dilate_mask(mask_bin, dilation)

        # Update buffer with current (original) frame
        tb.update(frame, mask_bin)

        # Inpaint
        result = tb.inpaint(frame, mask_bin)
        writer.write(result)

        if save_inpainted_frames:
            out_name = Path(fp).stem + ".png"
            cv2.imwrite(str(frame_out_dir / out_name), result)

        if (i + 1) % 10 == 0 or i == total - 1:
            filled_pct = 100.0 * mask_bin.sum() / (H * W)
            print(f"  [{i+1:>3}/{total}]  mask coverage: {filled_pct:.1f}%")

    writer.release()
    print(f"[DONE] Saved: {output_path}")

    if save_inpainted_frames:
        print(f"[DONE] Frames saved to: {frame_out_dir}")


# ──────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────

if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="Part 1 (GT-mask mode): temporal inpainting with GT masks")
    p.add_argument("--frames",  required=True, help="Frame folder  (e.g. data/Project3/bmx-trees)")
    p.add_argument("--masks",   required=True, help="GT mask folder (e.g. data/Project3/bmx-trees_mask)")
    p.add_argument("--output",  required=True, help="Output .mp4")
    p.add_argument("--dilation",     type=int,   default=5,
                   help="Mask dilation kernel size (0=off, default=5)")
    p.add_argument("--buffer_size",  type=int,   default=30,
                   help="Temporal buffer length in frames (default=30)")
    p.add_argument("--fps",          type=float, default=24.0)
    p.add_argument("--save_frames",  action="store_true",
                   help="Also save per-frame inpainted PNGs")
    args = p.parse_args()

    run(
        frames_dir=args.frames,
        masks_dir=args.masks,
        output_path=args.output,
        dilation=args.dilation,
        buffer_size=args.buffer_size,
        fps=args.fps,
        save_inpainted_frames=args.save_frames,
    )

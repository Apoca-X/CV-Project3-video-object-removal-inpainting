"""
Wild Video Preparation & Processing
AIAA 3201 - Introduction to Computer Vision, Spring 2026

Step 1: Extract frames from wild_video.mp4
Step 2: Run Part1 (GT-mask-free, pure auto detection)
Step 3: Run Part2 (SAM2 + ProPainter)

Usage:
  python scripts/prepare_wild_video.py \
      --video data/Project3/wild_video/wild_video.mp4 \
      --outdir data/Project3/wild_video \
      --max_frames 150 \
      --run_part1 \
      --run_part2
"""

import cv2
import numpy as np
import argparse
import os
import sys
import subprocess
from pathlib import Path


# ──────────────────────────────────────────────
# Step 1: Extract frames from video
# ──────────────────────────────────────────────

def extract_frames(video_path: str, out_dir: str,
                   max_frames: int = 150,
                   resize: tuple = None) -> int:
    """
    Extract frames from video file to out_dir as JPG.
    Returns number of frames extracted.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    fps    = cap.get(cv2.CAP_PROP_FPS)
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    n      = min(total, max_frames)

    print(f"[INFO] Video: {width}x{height}  fps={fps:.1f}  "
          f"total={total} frames  extracting first {n}")

    os.makedirs(out_dir, exist_ok=True)

    for i in range(n):
        ret, frame = cap.read()
        if not ret:
            break
        if resize:
            frame = cv2.resize(frame, resize)
        cv2.imwrite(os.path.join(out_dir, f"{i:05d}.jpg"), frame,
                    [cv2.IMWRITE_JPEG_QUALITY, 95])

    cap.release()
    print(f"[INFO] Extracted {n} frames to: {out_dir}")
    return n, fps


# ──────────────────────────────────────────────
# Step 2: Part 1 on wild video
# ──────────────────────────────────────────────

def run_part1(frames_dir: str, output_path: str, fps: float):
    cmd = [
        sys.executable,
        "part1/part1_handcrafted.py",
        "--input",  frames_dir,
        "--output", output_path,
        "--fps",    str(fps),
        "--motion_threshold", "1.0",   # lower threshold for wild video
        "--dilation", "15",
        "--buffer_size", "30",
        "--save_masks",
    ]
    print(f"\n[Part1] Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


# ──────────────────────────────────────────────
# Step 3: Part 2 (SAM2 + ProPainter) on wild video
# ──────────────────────────────────────────────

def run_part2(frames_dir: str, output_path: str, fps: float,
              sam2_ckpt: str = "sam2.1_hiera_large.pt",
              propainter_dir: str = "ProPainter",
              gpu: int = 1):
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)

    cmd = [
        sys.executable,
        "part2/part2_sam2_propainter.py",
        "--frames",    frames_dir,
        "--output",    output_path,
        "--sam2_ckpt", sam2_ckpt,
        "--propainter_dir", propainter_dir,
        "--fps",       str(fps),
        "--dilation",  "12",
        "--tmp_dir",   "tmp_part2_wild",
        "--fp16",
    ]
    print(f"\n[Part2] Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True, env=env)


# ──────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Wild video full pipeline")
    p.add_argument("--video",   required=True,
                   help="Input video file, e.g. data/Project3/wild_video/wild_video.mp4")
    p.add_argument("--outdir",  required=True,
                   help="Output base dir, e.g. data/Project3/wild_video")
    p.add_argument("--max_frames", type=int, default=150,
                   help="Max frames to extract (default 150 = ~5s at 30fps)")
    p.add_argument("--resize",  default=None,
                   help="Optional resize e.g. 960x540 (halves 1080p)")
    p.add_argument("--sam2_ckpt", default="sam2.1_hiera_large.pt")
    p.add_argument("--propainter_dir", default="ProPainter")
    p.add_argument("--gpu", type=int, default=1)
    p.add_argument("--run_part1", action="store_true")
    p.add_argument("--run_part2", action="store_true")
    args = p.parse_args()

    # Parse resize
    resize = None
    if args.resize:
        w, h = args.resize.split("x")
        resize = (int(w), int(h))

    # ── Extract frames ──────────────────────────
    frames_dir = str(Path(args.outdir) / "frames")
    n_frames, fps = extract_frames(
        args.video, frames_dir,
        max_frames=args.max_frames,
        resize=resize
    )

    os.makedirs("results", exist_ok=True)

    # ── Part 1 ──────────────────────────────────
    if args.run_part1:
        run_part1(
            frames_dir=frames_dir,
            output_path="results/wild_part1.mp4",
            fps=fps
        )
        print("[INFO] Part1 done → results/wild_part1.mp4")

    # ── Part 2 ──────────────────────────────────
    if args.run_part2:
        run_part2(
            frames_dir=frames_dir,
            output_path="results/wild_part2.mp4",
            fps=fps,
            sam2_ckpt=args.sam2_ckpt,
            propainter_dir=args.propainter_dir,
            gpu=args.gpu
        )
        print("[INFO] Part2 done → results/wild_part2.mp4")

    print("\n[DONE] All steps complete.")
    print("Results:")
    for f in Path("results").glob("wild_*.mp4"):
        print(f"  {f}")

"""
Part 2: SAM 2 + ProPainter Video Object Removal
AIAA 3201 - Introduction to Computer Vision, Spring 2026

Pipeline:
  1. YOLOv8 在第一帧检测动态目标 → 获取 bounding box prompts
  2. SAM 2 用 box prompts 在整个视频上传播 mask
  3. Mask 后处理（二值化 + 膨胀）
  4. ProPainter 读取帧文件夹 + mask文件夹 → 输出修复帧

Usage:
  # 用SAM2自动分割
  python part2/part2_sam2_propainter.py \
      --frames data/Project3/bmx-trees \
      --output results/bmx_part2.mp4 \
      --propainter_dir ProPainter

  # 直接用GT mask跳过分割（推荐先测试修复效果）
  python part2/part2_sam2_propainter.py \
      --frames data/Project3/bmx-trees \
      --output results/bmx_part2.mp4 \
      --gt_masks data/Project3/bmx-trees_mask \
      --propainter_dir ProPainter
"""

import os
import sys
import cv2
import numpy as np
import argparse
import subprocess
import shutil
from pathlib import Path
from typing import List, Optional


# ──────────────────────────────────────────────
# I/O helpers
# ──────────────────────────────────────────────

def load_sorted_images(folder: str, grayscale: bool = False) -> List[Path]:
    folder = Path(folder).resolve()
    if not folder.exists():
        raise FileNotFoundError(f"Folder not found: {folder}")
    paths = sorted(
        [f for f in folder.iterdir()
         if f.suffix.lower() in (".jpg", ".jpeg", ".png")],
        key=lambda f: f.name
    )
    if not paths:
        raise FileNotFoundError(f"No images in: {folder}")
    return paths


def frames_to_video(frames_dir: str, output_path: str, fps: float = 24.0):
    """
    ProPainter outputs inpaint_out.mp4 directly.
    Search for it recursively and copy to output_path.
    """
    import shutil
    base = Path(frames_dir)
    # Search for inpaint_out.mp4 in result dir and subdirs
    for search_dir in [base, base / "frames", base / "frames" / "frames"]:
        mp4 = search_dir / "inpaint_out.mp4"
        if mp4.exists():
            shutil.copy2(str(mp4), output_path)
            print(f"[INFO] Video copied: {mp4} -> {output_path}")
            return
    # Fallback: assemble from png/jpg frames
    print("[INFO] inpaint_out.mp4 not found, assembling from frames...")
    _assemble_video(frames_dir, output_path, fps)

def _assemble_video(frames_dir: str, output_path: str, fps: float = 24.0):
    # ProPainter saves to output/frames/ automatically, search recursively
    base = Path(frames_dir)
    paths = []
    for search_dir in [base, base / "frames", base / "frames" / "frames"]:
        if search_dir.exists():
            found = sorted(
                [f for f in search_dir.iterdir()
                 if f.suffix.lower() in (".jpg", ".png")],
                key=lambda f: f.name
            )
            if found:
                paths = found
                print(f"[INFO] Found {len(paths)} frames in {search_dir}")
                break
    if not paths:
        raise FileNotFoundError(f"No frames found under: {frames_dir}")
    first = cv2.imread(str(paths[0]))
    H, W = first.shape[:2]
    writer = cv2.VideoWriter(output_path,
                             cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (W, H))
    for p in paths:
        img = cv2.imread(str(p))
        if img is not None:
            writer.write(img)
    writer.release()
    print(f"[INFO] Video saved: {output_path}")


# ──────────────────────────────────────────────
# Step 1: YOLOv8 bbox detection on first frame
# ──────────────────────────────────────────────

DYNAMIC_CLASS_IDS = {0, 1, 2, 3, 5, 7}  # person bicycle car motorcycle bus truck

def detect_bboxes_yolo(frame: np.ndarray,
                        conf_thresh: float = 0.3) -> List[List[int]]:
    """Return list of [x1,y1,x2,y2] for dynamic objects."""
    try:
        from ultralytics import YOLO
        model = YOLO("yolov8n.pt")
        results = model(frame, verbose=False)
        bboxes = []
        for r in results:
            for box, cls, conf in zip(r.boxes.xyxy, r.boxes.cls, r.boxes.conf):
                if int(cls) in DYNAMIC_CLASS_IDS and float(conf) > conf_thresh:
                    bboxes.append([int(v) for v in box.tolist()])
        print(f"[INFO] YOLO detected {len(bboxes)} dynamic objects on first frame")
        return bboxes
    except Exception as e:
        print(f"[WARN] YOLO detection failed: {e}")
        return []


# ──────────────────────────────────────────────
# Step 2: SAM 2 video segmentation
# ──────────────────────────────────────────────

def run_sam2_segmentation(frames_dir: str,
                           sam2_checkpoint: str,
                           sam2_config: str,
                           masks_out_dir: str,
                           dilation: int = 10) -> int:
    """
    Run SAM 2 on frame folder, save binary masks to masks_out_dir.
    Returns number of frames processed.
    """
    import torch

    try:
        from sam2.build_sam import build_sam2_video_predictor
    except ImportError:
        raise ImportError(
            "SAM 2 not installed.\n"
            "Run: pip install git+https://github.com/facebookresearch/sam2.git"
        )

    frame_paths = load_sorted_images(frames_dir)
    first_frame = cv2.imread(str(frame_paths[0]))
    H, W = first_frame.shape[:2]
    N = len(frame_paths)

    os.makedirs(masks_out_dir, exist_ok=True)

    # Get bounding box prompts from YOLO on first frame
    bboxes = detect_bboxes_yolo(first_frame)

    if not bboxes:
        print("[WARN] No dynamic objects detected. Saving empty masks.")
        for i in range(N):
            cv2.imwrite(
                os.path.join(masks_out_dir, f"{i:05d}.png"),
                np.zeros((H, W), dtype=np.uint8)
            )
        return N

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] SAM 2 running on {device}, processing {N} frames ...")

    predictor = build_sam2_video_predictor(sam2_config, sam2_checkpoint,
                                            device=device)

    with torch.inference_mode():
        # SAM 2 requires JPEG frames; create a temp symlink dir if needed
        frames_dir_abs = str(Path(frames_dir).resolve())
        inference_state = predictor.init_state(video_path=frames_dir_abs)

        # Add each bbox as a separate object prompt on frame 0
        for obj_id, bbox in enumerate(bboxes):
            x1, y1, x2, y2 = bbox
            box = np.array([[x1, y1, x2, y2]], dtype=np.float32)
            predictor.add_new_points_or_box(
                inference_state=inference_state,
                frame_idx=0,
                obj_id=obj_id + 1,
                box=box
            )

        # Propagate through video
        all_masks = np.zeros((N, H, W), dtype=np.uint8)
        for frame_idx, obj_ids, mask_logits in \
                predictor.propagate_in_video(inference_state):
            combined = np.zeros((H, W), dtype=np.uint8)
            for ml in mask_logits:
                m = (ml[0].cpu().numpy() > 0.0).astype(np.uint8)
                combined = np.maximum(combined, m)
            all_masks[frame_idx] = combined

    # Post-process and save
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilation, dilation))
    for i, mask in enumerate(all_masks):
        if mask.any() and dilation > 0:
            mask = cv2.dilate(mask, kernel)
        cv2.imwrite(
            os.path.join(masks_out_dir, f"{i:05d}.png"),
            mask * 255  # ProPainter expects white=hole, black=background
        )

    print(f"[INFO] SAM 2 masks saved to: {masks_out_dir}")
    return N


# ──────────────────────────────────────────────
# Step 3: Copy GT masks (alternative to SAM2)
# ──────────────────────────────────────────────

def prepare_gt_masks(gt_masks_dir: str, masks_out_dir: str,
                     dilation: int = 5):
    """
    Copy and rename GT masks to 00000.png format for ProPainter.
    GT masks are already 0/255, ProPainter expects white=hole.
    """
    src_paths = load_sorted_images(gt_masks_dir)
    os.makedirs(masks_out_dir, exist_ok=True)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilation, dilation))

    for i, src in enumerate(src_paths):
        mask = cv2.imread(str(src), cv2.IMREAD_GRAYSCALE)
        mask_bin = (mask > 127).astype(np.uint8) * 255
        if dilation > 0:
            mask_bin = cv2.dilate(mask_bin, kernel)
        dst = os.path.join(masks_out_dir, f"{i:05d}.png")
        cv2.imwrite(dst, mask_bin)

    print(f"[INFO] {len(src_paths)} GT masks prepared in: {masks_out_dir}")


# ──────────────────────────────────────────────
# Step 4: Rename frames to 00000.jpg for ProPainter
# ──────────────────────────────────────────────

def prepare_frames_for_propainter(frames_dir: str,
                                   frames_out_dir: str):
    """
    ProPainter expects frames named 00000.jpg, 00001.jpg ...
    Copy and rename if necessary.
    """
    src_paths = load_sorted_images(frames_dir)
    os.makedirs(frames_out_dir, exist_ok=True)

    for i, src in enumerate(src_paths):
        dst = os.path.join(frames_out_dir, f"{i:05d}.jpg")
        if not os.path.exists(dst):
            img = cv2.imread(str(src))
            cv2.imwrite(dst, img)

    print(f"[INFO] {len(src_paths)} frames prepared in: {frames_out_dir}")


# ──────────────────────────────────────────────
# Step 5: Run ProPainter
# ──────────────────────────────────────────────

def run_propainter(frames_dir: str, masks_dir: str,
                   output_dir: str, propainter_dir: str,
                   height: int = -1, width: int = -1,
                   fp16: bool = False):
    """Call ProPainter's inference script."""

    pp_dir = Path(propainter_dir).resolve()

    # Auto-clone if not present
    if not pp_dir.exists():
        print(f"[INFO] Cloning ProPainter to {pp_dir} ...")
        subprocess.run([
            "git", "clone",
            "https://github.com/sczhou/ProPainter",
            str(pp_dir)
        ], check=True)
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-r",
             str(pp_dir / "requirements.txt")],
            check=True
        )

    # Download weights if needed
    weights_dir = pp_dir / "weights"
    if not weights_dir.exists() or not any(weights_dir.iterdir()):
        print("[INFO] Downloading ProPainter weights ...")
        weights_dir.mkdir(exist_ok=True)
        weight_files = {
            "ProPainter.pth":
                "https://github.com/sczhou/ProPainter/releases/download/v0.1.0/ProPainter.pth",
            "recurrent_flow_completion.pth":
                "https://github.com/sczhou/ProPainter/releases/download/v0.1.0/recurrent_flow_completion.pth",
            "raft-things.pth":
                "https://github.com/sczhou/ProPainter/releases/download/v0.1.0/raft-things.pth",
        }
        for fname, url in weight_files.items():
            out_path = weights_dir / fname
            if not out_path.exists():
                print(f"  Downloading {fname} ...")
                subprocess.run(["wget", "-q", "-O", str(out_path), url], check=True)

    frames_dir = str(Path(frames_dir).resolve())
    masks_dir = str(Path(masks_dir).resolve())
    output_dir = str(Path(output_dir).resolve())
    os.makedirs(output_dir, exist_ok=True)

    cmd = [
        sys.executable,
        str(pp_dir / "inference_propainter.py"),
        "--video",  frames_dir,
        "--mask",   masks_dir,
        "--output", output_dir,
        "--width",  str(width)  if width  > 0 else "432",
        "--height", str(height) if height > 0 else "240",
        "--ref_stride",      "10",
        "--neighbor_length", "10",
        "--subvideo_length", "80",

    ]
    if fp16:
        cmd.append("--fp16")

    print(f"[INFO] Running ProPainter ...")
    print(f"  cmd: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)
    print(f"[INFO] ProPainter done. Results in: {output_dir}")


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────

def run_part2(frames_dir: str,
              output_path: str,
              propainter_dir: str = "ProPainter",
              gt_masks_dir: Optional[str] = None,
              sam2_checkpoint: str = "sam2.1_hiera_large.pt",
              sam2_config: str = "configs/sam2.1/sam2.1_hiera_l.yaml",
              dilation: int = 10,
              fps: float = 24.0,
              fp16: bool = False,
              tmp_dir: str = "tmp_part2"):

    scene_name = Path(frames_dir).name
    tmp = Path(tmp_dir) / scene_name
    frames_pp  = str(tmp / "frames")    # renamed frames for ProPainter
    masks_pp   = str(tmp / "masks")     # masks for ProPainter
    results_pp = str(tmp / "results")   # ProPainter output frames

    os.makedirs(str(tmp), exist_ok=True)

    # ── Step 1: Prepare frames ──────────────────
    print("\n[Step 1] Preparing frames ...")
    prepare_frames_for_propainter(frames_dir, frames_pp)

    # ── Step 2: Prepare masks ───────────────────
    if gt_masks_dir:
        print("\n[Step 2] Using GT masks ...")
        prepare_gt_masks(gt_masks_dir, masks_pp, dilation=dilation)
    else:
        print("\n[Step 2] Running SAM 2 segmentation ...")
        run_sam2_segmentation(
            frames_dir=frames_pp,
            sam2_checkpoint=sam2_checkpoint,
            sam2_config=sam2_config,
            masks_out_dir=masks_pp,
            dilation=dilation
        )

    # ── Step 3: ProPainter ──────────────────────
    print("\n[Step 3] Running ProPainter ...")
    run_propainter(
        frames_dir=frames_pp,
        masks_dir=masks_pp,
        output_dir=results_pp,
        propainter_dir=propainter_dir,
        fp16=fp16,
    )

    # ── Step 4: Assemble output video ───────────
    print("\n[Step 4] Assembling output video ...")
    os.makedirs(str(Path(output_path).parent), exist_ok=True)
    frames_to_video(results_pp, output_path, fps)

    print(f"\n[DONE] Part 2 complete → {output_path}")


# ──────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Part 2: SAM2 + ProPainter")
    p.add_argument("--frames",   required=True,
                   help="Input frame folder (e.g. data/Project3/bmx-trees)")
    p.add_argument("--output",   required=True,
                   help="Output .mp4 path")
    p.add_argument("--propainter_dir", default="ProPainter",
                   help="Path to ProPainter repo (auto-cloned if absent)")
    p.add_argument("--gt_masks", default=None,
                   help="Use GT mask folder instead of SAM2 (recommended for testing)")
    p.add_argument("--sam2_ckpt",
                   default="sam2.1_hiera_large.pt",
                   help="SAM 2 checkpoint path")
    p.add_argument("--sam2_cfg",
                   default="configs/sam2.1/sam2.1_hiera_l.yaml",
                   help="SAM 2 config (relative to sam2 package or absolute)")
    p.add_argument("--dilation",  type=int,   default=10)
    p.add_argument("--fps",       type=float, default=24.0)
    p.add_argument("--fp16",      action="store_true",
                   help="Use FP16 for ProPainter (saves VRAM)")
    p.add_argument("--tmp_dir",   default="tmp_part2")
    args = p.parse_args()

    run_part2(
        frames_dir=args.frames,
        output_path=args.output,
        propainter_dir=args.propainter_dir,
        gt_masks_dir=args.gt_masks,
        sam2_checkpoint=args.sam2_ckpt,
        sam2_config=args.sam2_cfg,
        dilation=args.dilation,
        fps=args.fps,
        fp16=args.fp16,
        tmp_dir=args.tmp_dir,
    )

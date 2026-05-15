"""
Part 2: SOTA AI-driven Video Object Removal Pipeline
AIAA 3201 - Introduction to Computer Vision, Spring 2026

Pipeline:
  Option A: Track-Anything (SAM + XMem)  → ProPainter
  Option B: SAM 2 (Meta)                 → ProPainter   [DEFAULT]
  Option C: VGGT4D                        → ProPainter
  Option D: Custom open-source method     → ProPainter

Usage:
  python part2_sota.py --input video.mp4 --output result.mp4 --seg sam2
"""

import os
import sys
import argparse
import subprocess
import shutil
import numpy as np
import cv2
from pathlib import Path
from typing import List, Optional


# ══════════════════════════════════════════════════════════════════
# Helper utilities
# ══════════════════════════════════════════════════════════════════

def video_to_frames(video_path: str, out_dir: str) -> List[str]:
    """Extract frames from a video to a directory. Returns sorted frame paths."""
    os.makedirs(out_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    paths = []
    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        p = os.path.join(out_dir, f"{idx:05d}.jpg")
        cv2.imwrite(p, frame)
        paths.append(p)
        idx += 1
    cap.release()
    return paths


def frames_to_video(frames_dir: str, output_path: str,
                    fps: float = 30.0):
    """Reassemble frames into a video."""
    frames = sorted(Path(frames_dir).glob("*.jpg")) + \
             sorted(Path(frames_dir).glob("*.png"))
    if not frames:
        raise ValueError(f"No frames found in {frames_dir}")
    first = cv2.imread(str(frames[0]))
    h, w = first.shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))
    for f in frames:
        img = cv2.imread(str(f))
        writer.write(img)
    writer.release()


def get_video_info(video_path: str):
    cap = cv2.VideoCapture(video_path)
    fps    = cap.get(cv2.CAP_PROP_FPS)
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return fps, width, height, total


# ══════════════════════════════════════════════════════════════════
# Segmentation Option B: SAM 2  (Default)
# ══════════════════════════════════════════════════════════════════

class SAM2Segmentor:
    """
    Wrapper around Meta's SAM 2 for video object segmentation.
    Uses automatic mask generation on the first frame to find all
    dynamic objects, then propagates through the video.

    Installation:
        pip install sam-2  # or: pip install git+https://github.com/facebookresearch/sam2
    """

    def __init__(self, checkpoint: str = "sam2_hiera_large.pt",
                 config: str = "sam2_hiera_l.yaml"):
        from sam2.build_sam import build_sam2_video_predictor
        self.predictor = build_sam2_video_predictor(config, checkpoint)
        print(f"[INFO] SAM 2 loaded: {checkpoint}")

    def generate_masks(self, frames_dir: str,
                       target_classes: Optional[List[str]] = None) -> np.ndarray:
        """
        Run SAM2 video segmentation.

        Args:
            frames_dir: Directory of JPEG frames (sorted).
            target_classes: Not used by SAM2 directly (it's class-agnostic).
                            Use a YOLO pre-filter to select bounding box prompts.

        Returns:
            masks: np.ndarray of shape (N, H, W) uint8, value 1 = dynamic object.
        """
        import torch
        frame_paths = sorted(Path(frames_dir).glob("*.jpg"))
        if not frame_paths:
            raise ValueError(f"No frames in {frames_dir}")

        with torch.inference_mode():
            # Initialize the predictor with the video directory
            inference_state = self.predictor.init_state(video_path=str(frames_dir))

            # Auto-generate prompts from first frame using YOLOv8 bboxes
            first_frame = cv2.imread(str(frame_paths[0]))
            bboxes = self._get_dynamic_bboxes_yolo(first_frame)

            if not bboxes:
                print("[WARN] No dynamic objects detected in first frame.")
                H, W = first_frame.shape[:2]
                N = len(frame_paths)
                return np.zeros((N, H, W), dtype=np.uint8)

            # Add each detected bounding box as a positive prompt
            for obj_id, bbox in enumerate(bboxes):
                x1, y1, x2, y2 = bbox
                box = np.array([[x1, y1, x2, y2]], dtype=np.float32)
                self.predictor.add_new_points_or_box(
                    inference_state=inference_state,
                    frame_idx=0,
                    obj_id=obj_id + 1,
                    box=box)

            # Propagate through entire video
            H, W = first_frame.shape[:2]
            N = len(frame_paths)
            masks = np.zeros((N, H, W), dtype=np.uint8)

            for frame_idx, obj_ids, mask_logits in \
                    self.predictor.propagate_in_video(inference_state):
                combined = np.zeros((H, W), dtype=np.uint8)
                for mask_logit in mask_logits:
                    m = (mask_logit[0].cpu().numpy() > 0).astype(np.uint8)
                    combined = np.maximum(combined, m)
                masks[frame_idx] = combined

        return masks

    def _get_dynamic_bboxes_yolo(self, frame: np.ndarray,
                                   conf_thresh: float = 0.4) -> List[List[int]]:
        """Use YOLOv8 to get bounding boxes for dynamic objects."""
        try:
            from ultralytics import YOLO
            model = YOLO("yolov8n.pt")
            results = model(frame, verbose=False)
            DYNAMIC_IDS = {0, 1, 2, 3, 5, 7}
            bboxes = []
            for r in results:
                for box, cls, conf in zip(r.boxes.xyxy, r.boxes.cls, r.boxes.conf):
                    if int(cls) in DYNAMIC_IDS and float(conf) > conf_thresh:
                        bboxes.append([int(v) for v in box.tolist()])
            return bboxes
        except Exception as e:
            print(f"[WARN] YOLO bbox extraction failed: {e}. Returning empty list.")
            return []


# ══════════════════════════════════════════════════════════════════
# Segmentation Option A: Track-Anything
# ══════════════════════════════════════════════════════════════════

class TrackAnythingSegmentor:
    """
    Wrapper for Track-Anything (SAM + XMem).
    Requires: https://github.com/gaomingqi/Track-Anything

    This class provides an interface consistent with SAM2Segmentor.
    """

    def __init__(self, sam_checkpoint: str = "sam_vit_h_4b8939.pth",
                 xmem_checkpoint: str = "XMem-s012.pth"):
        # Add Track-Anything to path
        sys.path.insert(0, "Track-Anything")
        from track_anything import TrackingAnything
        self.tracker = TrackingAnything(sam_checkpoint, xmem_checkpoint,
                                        device="cuda")
        print("[INFO] Track-Anything loaded.")

    def generate_masks(self, frames_dir: str,
                       target_classes: Optional[List[str]] = None) -> np.ndarray:
        frame_paths = sorted(Path(frames_dir).glob("*.jpg"))
        first = cv2.imread(str(frame_paths[0]))
        H, W = first.shape[:2]
        N = len(frame_paths)

        # Step 1: SAM on first frame – get initial masks
        bboxes = self._get_dynamic_bboxes_yolo(first)
        if not bboxes:
            return np.zeros((N, H, W), dtype=np.uint8)

        sam_mask, _, _ = self.tracker.first_frame_click(
            image=cv2.cvtColor(first, cv2.COLOR_BGR2RGB),
            points=np.array([[((b[0]+b[2])//2, (b[1]+b[3])//2) for b in bboxes]]),
            labels=np.array([[1] * len(bboxes)]),
            multimask=True)

        # Step 2: XMem propagation
        masks = np.zeros((N, H, W), dtype=np.uint8)
        masks[0] = (sam_mask > 0).astype(np.uint8)

        template_mask = sam_mask
        for i, fpath in enumerate(frame_paths[1:], 1):
            img = cv2.cvtColor(cv2.imread(str(fpath)), cv2.COLOR_BGR2RGB)
            pred_mask, _ = self.tracker.generator(
                images=[img], template_mask=template_mask)
            masks[i] = (pred_mask > 0).astype(np.uint8)
            template_mask = pred_mask

        return masks

    def _get_dynamic_bboxes_yolo(self, frame):
        try:
            from ultralytics import YOLO
            model = YOLO("yolov8n.pt")
            results = model(frame, verbose=False)
            DYNAMIC_IDS = {0, 1, 2, 3, 5, 7}
            bboxes = []
            for r in results:
                for box, cls, conf in zip(r.boxes.xyxy, r.boxes.cls, r.boxes.conf):
                    if int(cls) in DYNAMIC_IDS and float(conf) > 0.4:
                        bboxes.append([int(v) for v in box.tolist()])
            return bboxes
        except Exception:
            return []


# ══════════════════════════════════════════════════════════════════
# Segmentation Option C: VGGT4D
# ══════════════════════════════════════════════════════════════════

class VGGT4DSegmentor:
    """
    Wrapper for VGGT4D: Mining Motion Cues in Visual Geometry Transformers
    for 4D Scene Reconstruction.
    Requires: https://github.com/YuHu0621/VGGT4D

    Key idea: Use Gram Similarity in ViT attention maps to find dynamic regions
    in a training-free, zero-shot manner.
    """

    def __init__(self, vggt_checkpoint: str = "vggt_model.pth"):
        sys.path.insert(0, "VGGT4D")
        from vggt4d import VGGT4DPipeline
        self.pipeline = VGGT4DPipeline(vggt_checkpoint)
        print("[INFO] VGGT4D loaded.")

    def generate_masks(self, frames_dir: str,
                       target_classes=None) -> np.ndarray:
        frame_paths = sorted(Path(frames_dir).glob("*.jpg"))
        frames = [cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
                  for p in frame_paths]
        masks = self.pipeline.segment_dynamic(frames)  # returns (N, H, W)
        return masks.astype(np.uint8)


# ══════════════════════════════════════════════════════════════════
# Inpainting: ProPainter
# ══════════════════════════════════════════════════════════════════

class ProPainterInpainter:
    """
    Wrapper around ProPainter (ICCV 2023).
    Source: https://github.com/sczhou/ProPainter

    ProPainter uses:
      - Dual-domain Propagation: Optical Flow + Feature Propagation
      - Sparse Transformer for large-hole inpainting

    Installation:
        git clone https://github.com/sczhou/ProPainter
        cd ProPainter && pip install -r requirements.txt
    """

    def __init__(self, propainter_dir: str = "ProPainter",
                 weights_dir: str = "ProPainter/weights"):
        self.pp_dir = propainter_dir
        self.weights_dir = weights_dir
        self._check_install()

    def _check_install(self):
        if not os.path.isdir(self.pp_dir):
            print("[INFO] Cloning ProPainter …")
            subprocess.run([
                "git", "clone",
                "https://github.com/sczhou/ProPainter",
                self.pp_dir
            ], check=True)
            subprocess.run(
                [sys.executable, "-m", "pip", "install", "-r",
                 os.path.join(self.pp_dir, "requirements.txt")],
                check=True)

    def run(self, frames_dir: str, masks_dir: str, output_dir: str,
            video_len: int = -1,
            width: int = -1, height: int = -1,
            ref_stride: int = 10,
            neighbor_length: int = 10,
            subvideo_length: int = 80,
            fp16: bool = False):
        """
        Call ProPainter's inference script directly.

        Args:
            frames_dir:  Directory of input frames (jpg/png).
            masks_dir:   Directory of mask frames (png, white=hole).
            output_dir:  Where ProPainter saves restored frames.
        """
        os.makedirs(output_dir, exist_ok=True)
        cmd = [
            sys.executable,
            os.path.join(self.pp_dir, "inference_propainter.py"),
            "--video",      frames_dir,
            "--mask",       masks_dir,
            "--output",     output_dir,
            "--ref_stride",        str(ref_stride),
            "--neighbor_length",   str(neighbor_length),
            "--subvideo_length",   str(subvideo_length),
            "--ckpt_path",         self.weights_dir,
        ]
        if width > 0:
            cmd += ["--width", str(width)]
        if height > 0:
            cmd += ["--height", str(height)]
        if fp16:
            cmd += ["--fp16"]
        if video_len > 0:
            cmd += ["--video_len", str(video_len)]

        print(f"[INFO] Running ProPainter:\n  {' '.join(cmd)}")
        subprocess.run(cmd, check=True, cwd=self.pp_dir)
        print(f"[INFO] ProPainter completed. Results in: {output_dir}")


# ══════════════════════════════════════════════════════════════════
# Mask Post-processing Utilities
# ══════════════════════════════════════════════════════════════════

def save_masks_as_images(masks: np.ndarray, masks_dir: str):
    """Save (N, H, W) uint8 mask array as white-on-black PNG images."""
    os.makedirs(masks_dir, exist_ok=True)
    for i, m in enumerate(masks):
        cv2.imwrite(os.path.join(masks_dir, f"{i:05d}.png"), m * 255)


def dilate_masks(masks: np.ndarray, kernel_size: int = 15) -> np.ndarray:
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                       (kernel_size, kernel_size))
    out = np.zeros_like(masks)
    for i, m in enumerate(masks):
        out[i] = cv2.dilate(m, kernel)
    return out


# ══════════════════════════════════════════════════════════════════
# Main Pipeline
# ══════════════════════════════════════════════════════════════════

def run_part2_pipeline(input_video: str,
                       output_video: str,
                       seg_method: str = "sam2",
                       sam2_checkpoint: str = "sam2_hiera_large.pt",
                       sam2_config: str   = "sam2_hiera_l.yaml",
                       propainter_dir: str = "ProPainter",
                       dilation_size: int = 10,
                       tmp_dir: str = "tmp_part2",
                       fp16: bool = False):

    os.makedirs(tmp_dir, exist_ok=True)
    frames_dir  = os.path.join(tmp_dir, "frames")
    masks_dir   = os.path.join(tmp_dir, "masks")
    results_dir = os.path.join(tmp_dir, "results")

    # ── Step 1: Extract frames ──────────────────────────────────
    print("[Step 1] Extracting frames …")
    fps, W, H, N = get_video_info(input_video)
    video_to_frames(input_video, frames_dir)

    # ── Step 2: Dynamic object segmentation ────────────────────
    print(f"[Step 2] Segmenting with: {seg_method} …")
    if seg_method == "sam2":
        segmentor = SAM2Segmentor(sam2_checkpoint, sam2_config)
    elif seg_method == "trackanything":
        segmentor = TrackAnythingSegmentor()
    elif seg_method == "vggt4d":
        segmentor = VGGT4DSegmentor()
    else:
        raise ValueError(f"Unknown segmentation method: {seg_method}")

    masks = segmentor.generate_masks(frames_dir)          # (N, H, W) uint8

    # ── Step 3: Post-process masks ──────────────────────────────
    print("[Step 3] Post-processing masks …")
    masks = dilate_masks(masks, dilation_size)
    save_masks_as_images(masks, masks_dir)

    # ── Step 4: ProPainter inpainting ───────────────────────────
    print("[Step 4] Running ProPainter …")
    inpainter = ProPainterInpainter(propainter_dir)
    inpainter.run(frames_dir, masks_dir, results_dir,
                  fp16=fp16)

    # ── Step 5: Reassemble video ────────────────────────────────
    print("[Step 5] Reassembling output video …")
    frames_to_video(results_dir, output_video, fps)
    print(f"[DONE] Output saved to: {output_video}")


# ══════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(
        description="Part 2: SOTA AI-driven Video Object Removal")
    p.add_argument("--input",    required=True, help="Input video path")
    p.add_argument("--output",   required=True, help="Output video path")
    p.add_argument("--seg",      default="sam2",
                   choices=["sam2", "trackanything", "vggt4d"],
                   help="Segmentation method (default: sam2)")
    p.add_argument("--sam2_ckpt",   default="sam2_hiera_large.pt")
    p.add_argument("--sam2_cfg",    default="sam2_hiera_l.yaml")
    p.add_argument("--propainter_dir", default="ProPainter")
    p.add_argument("--dilation",  type=int,  default=10)
    p.add_argument("--tmp_dir",   default="tmp_part2")
    p.add_argument("--fp16",      action="store_true",
                   help="Use FP16 for ProPainter (faster, lower VRAM)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_part2_pipeline(
        input_video=args.input,
        output_video=args.output,
        seg_method=args.seg,
        sam2_checkpoint=args.sam2_ckpt,
        sam2_config=args.sam2_cfg,
        propainter_dir=args.propainter_dir,
        dilation_size=args.dilation,
        tmp_dir=args.tmp_dir,
        fp16=args.fp16,
    )

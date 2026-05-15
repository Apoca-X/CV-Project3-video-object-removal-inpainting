"""
Part 1: Hand-crafted Video Object Removal Pipeline
AIAA 3201 - Introduction to Computer Vision, Spring 2026

Pipeline:
  1. Object Detection & Segmentation (YOLOv8-Seg / Mask R-CNN)
  2. Dynamic Object Filtering via Sparse Optical Flow (Lucas-Kanade)
  3. Mask Dilation & Post-processing
  4. Temporal Background Propagation + cv2.inpaint fallback
"""

import cv2
import numpy as np
import argparse
import os
from pathlib import Path
from typing import List, Tuple, Optional

# ─────────────────────────────────────────────
# Dynamic classes to remove (COCO class IDs)
# 0=person, 1=bicycle, 2=car, 3=motorcycle, 5=bus, 7=truck
DYNAMIC_CLASS_IDS = {0, 1, 2, 3, 5, 7}
DYNAMIC_CLASS_NAMES = {"person", "bicycle", "car", "motorcycle", "bus", "truck"}
# ─────────────────────────────────────────────


# ══════════════════════════════════════════════
# Step 1 & 2: Mask Extraction + Dynamic Filtering
# ══════════════════════════════════════════════

def load_yolo_model(weights: str = "yolov8n-seg.pt"):
    """Load YOLOv8 segmentation model. Falls back to Mask R-CNN if unavailable."""
    try:
        from ultralytics import YOLO
        model = YOLO(weights)
        print(f"[INFO] Loaded YOLOv8 segmentation model: {weights}")
        return model, "yolo"
    except ImportError:
        print("[WARN] ultralytics not found; falling back to Mask R-CNN (torchvision).")
        return load_maskrcnn_model(), "maskrcnn"


def load_maskrcnn_model():
    import torch
    import torchvision
    model = torchvision.models.detection.maskrcnn_resnet50_fpn(pretrained=True)
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    print(f"[INFO] Loaded Mask R-CNN on {device}")
    return model


def extract_masks_yolo(model, frame: np.ndarray) -> List[np.ndarray]:
    """Run YOLOv8-seg inference and return per-instance binary masks."""
    results = model(frame, verbose=False)
    masks = []
    for r in results:
        if r.masks is None:
            continue
        for seg_mask, cls in zip(r.masks.data, r.boxes.cls):
            if int(cls) in DYNAMIC_CLASS_IDS:
                m = seg_mask.cpu().numpy()
                m = cv2.resize(m, (frame.shape[1], frame.shape[0]),
                               interpolation=cv2.INTER_NEAREST)
                masks.append((m > 0.5).astype(np.uint8))
    return masks


def extract_masks_maskrcnn(model, frame: np.ndarray) -> List[np.ndarray]:
    """Run Mask R-CNN inference and return per-instance binary masks."""
    import torch
    import torchvision.transforms.functional as F
    device = next(model.parameters()).device
    img_t = F.to_tensor(frame).unsqueeze(0).to(device)
    with torch.no_grad():
        preds = model(img_t)[0]
    masks = []
    for i, (label, score, mask) in enumerate(
            zip(preds["labels"], preds["scores"], preds["masks"])):
        if score < 0.5:
            continue
        if int(label) not in DYNAMIC_CLASS_IDS:
            continue
        m = mask.squeeze().cpu().numpy()
        masks.append((m > 0.5).astype(np.uint8))
    return masks


def compute_optical_flow_motion(prev_gray: np.ndarray,
                                 curr_gray: np.ndarray,
                                 mask: np.ndarray,
                                 motion_threshold: float = 1.5) -> bool:
    """
    Use sparse Lucas-Kanade optical flow to decide whether a masked
    region contains a truly *dynamic* (moving) object.

    Returns True if the object is dynamic (should be removed).
    """
    # Sample feature points inside the mask
    pts = cv2.goodFeaturesToTrack(prev_gray, maxCorners=100, qualityLevel=0.01,
                                   minDistance=5, mask=mask)
    if pts is None or len(pts) < 5:
        # Not enough texture – assume static
        return False

    next_pts, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, pts, None)
    good_prev = pts[status == 1]
    good_next = next_pts[status == 1]

    if len(good_prev) == 0:
        return False

    flow_mag = np.linalg.norm(good_next - good_prev, axis=1)
    mean_motion = np.mean(flow_mag)
    return mean_motion > motion_threshold


def dilate_mask(mask: np.ndarray, kernel_size: int = 15) -> np.ndarray:
    """Dilate mask to cover motion blur & boundary artifacts."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                       (kernel_size, kernel_size))
    return cv2.dilate(mask, kernel)


# ══════════════════════════════════════════════
# Step 3 & 4: Inpainting (Temporal + Spatial)
# ══════════════════════════════════════════════

class TemporalBackgroundBuffer:
    """
    Maintains a rolling buffer of 'clean' background pixels per location.
    For each pixel (y, x), stores up to `buffer_size` frames where that
    pixel was NOT masked. When inpainting, we first try to borrow pixels
    from this temporal buffer before falling back to spatial inpainting.
    """

    def __init__(self, height: int, width: int, buffer_size: int = 15):
        self.h, self.w = height, width
        self.buffer_size = buffer_size
        # Shape: (buffer_size, H, W, 3) – ring buffer
        self.buffer = np.zeros((buffer_size, height, width, 3), dtype=np.uint8)
        self.valid  = np.zeros((buffer_size, height, width), dtype=bool)
        self.idx    = 0  # current ring buffer position

    def update(self, frame: np.ndarray, combined_mask: np.ndarray):
        """Add a frame to the buffer. Only store pixels NOT covered by mask."""
        slot = self.idx % self.buffer_size
        self.buffer[slot] = frame
        self.valid[slot]  = (combined_mask == 0)
        self.idx += 1

    def inpaint(self, frame: np.ndarray,
                combined_mask: np.ndarray) -> np.ndarray:
        """
        For masked pixels, try temporal borrowing first, then cv2.inpaint.
        """
        result = frame.copy()
        mask_bool = combined_mask.astype(bool)

        if not mask_bool.any():
            return result

        # --- Temporal borrowing ---
        # For each masked pixel, find the most recent valid frame
        ys, xs = np.where(mask_bool)
        filled = np.zeros(mask_bool.shape, dtype=bool)

        # Iterate from most recent to oldest buffer entry
        for offset in range(1, min(self.idx, self.buffer_size) + 1):
            slot = (self.idx - offset) % self.buffer_size
            can_borrow = self.valid[slot][ys, xs] & ~filled[ys, xs]
            if can_borrow.any():
                result[ys[can_borrow], xs[can_borrow]] = \
                    self.buffer[slot][ys[can_borrow], xs[can_borrow]]
                filled[ys[can_borrow], xs[can_borrow]] = True

        # --- Spatial inpainting fallback ---
        remaining_mask = (mask_bool & ~filled).astype(np.uint8) * 255
        if remaining_mask.any():
            result = cv2.inpaint(result, remaining_mask,
                                 inpaintRadius=5, flags=cv2.INPAINT_TELEA)

        return result


# ══════════════════════════════════════════════
# I/O helpers  –  support both video files and frame folders
# ══════════════════════════════════════════════

def load_frame_sequence(input_path: str) -> List[Tuple[str, np.ndarray]]:
    """
    Load frames from either:
      - a video file  (.mp4 / .avi / …)
      - a directory   containing jpg/png frame images

    Returns sorted list of (filepath_or_index_str, frame_bgr).
    """
    p = Path(input_path)
    if p.is_dir():
        exts = ("*.jpg", "*.jpeg", "*.JPG", "*.png", "*.PNG")
        paths = []
        for ext in exts:
            paths.extend(p.glob(ext))
        paths = sorted(paths)
        if not paths:
            raise IOError(f"No image frames found in directory: {input_path}")
        frames = []
        for fp in paths:
            img = cv2.imread(str(fp))
            if img is None:
                raise IOError(f"Cannot read image: {fp}")
            frames.append((str(fp), img))
        return frames
    else:
        cap = cv2.VideoCapture(str(input_path))
        if not cap.isOpened():
            raise IOError(f"Cannot open video file: {input_path}")
        frames = []
        idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append((str(idx), frame))
            idx += 1
        cap.release()
        return frames


# ══════════════════════════════════════════════
# Main Pipeline
# ══════════════════════════════════════════════

def process_video(input_path: str,
                  output_path: str,
                  model_type: str = "yolo",
                  yolo_weights: str = "yolov8n-seg.pt",
                  motion_threshold: float = 1.5,
                  dilation_size: int = 15,
                  buffer_size: int = 20,
                  fps: float = 24.0,
                  save_masks: bool = False) -> dict:
    """
    Full Part-1 pipeline.
    input_path can be a video file OR a directory of frame images.
    Returns a dict with per-frame statistics for evaluation.
    """
    # ── Load all frames ──────────────────────────────────────────
    print(f"[INFO] Loading frames from: {input_path}")
    frame_list = load_frame_sequence(input_path)
    total  = len(frame_list)
    height, width = frame_list[0][1].shape[:2]
    print(f"[INFO] Found {total} frames, size={width}x{height}")

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    if not out.isOpened():
        raise IOError(f"Cannot open VideoWriter for: {output_path}")

    if save_masks:
        mask_dir = Path(output_path).parent / f"masks_part1_{Path(input_path).name}"
        mask_dir.mkdir(parents=True, exist_ok=True)

    # Load model
    if model_type == "yolo":
        model, mtype = load_yolo_model(yolo_weights)
    else:
        model, mtype = load_maskrcnn_model(), "maskrcnn"

    tb = TemporalBackgroundBuffer(height, width, buffer_size)

    prev_gray: Optional[np.ndarray] = None
    stats = {"frames": [], "n_removed_objects": []}

    print(f"[INFO] Processing {total} frames …")

    for frame_idx, (fpath, frame) in enumerate(frame_list):

        curr_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # ── 1. Extract candidate masks ──
        if mtype == "yolo":
            raw_masks = extract_masks_yolo(model, frame)
        else:
            raw_masks = extract_masks_maskrcnn(model, frame)

        # ── 2. Dynamic filtering via optical flow ──
        dynamic_masks = []
        for m in raw_masks:
            if prev_gray is None:
                dynamic_masks.append(m)
            else:
                if compute_optical_flow_motion(
                        prev_gray, curr_gray, m, motion_threshold):
                    dynamic_masks.append(m)

        # ── 3. Combine & dilate masks ──
        combined_mask = np.zeros((height, width), dtype=np.uint8)
        for m in dynamic_masks:
            combined_mask = np.maximum(combined_mask, m)
        if combined_mask.any():
            combined_mask = dilate_mask(combined_mask, dilation_size)

        # ── 4. Update temporal buffer BEFORE inpainting ──
        tb.update(frame, combined_mask)

        # ── 5. Inpaint ──
        result = tb.inpaint(frame, combined_mask)

        out.write(result)

        if save_masks:
            cv2.imwrite(str(mask_dir / f"mask_{frame_idx:05d}.png"),
                        combined_mask * 255)

        stats["frames"].append(frame_idx)
        stats["n_removed_objects"].append(len(dynamic_masks))


        prev_gray = curr_gray

        if (frame_idx + 1) % 10 == 0:
            print(f"  [{frame_idx+1}/{total}] dynamic objects this frame: "
                  f"{len(dynamic_masks)}")

    out.release()
    print(f"[INFO] Saved output to: {output_path}")
    return stats


# ══════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(
        description="Part 1: Hand-crafted Video Object Removal\n"
                    "  --input can be a video file OR a folder of frame images")
    p.add_argument("--input",  required=True,
                   help="Input: video file (.mp4/.avi) OR frame folder")
    p.add_argument("--output", required=True,
                   help="Output video path (.mp4)")
    p.add_argument("--model",  default="yolo",
                   choices=["yolo", "maskrcnn"],
                   help="Detection backbone (default: yolo)")
    p.add_argument("--weights", default="yolov8n-seg.pt",
                   help="YOLOv8-Seg weights file")
    p.add_argument("--motion_threshold", type=float, default=1.5,
                   help="LK flow magnitude threshold for dynamic filtering")
    p.add_argument("--dilation", type=int, default=15,
                   help="Mask dilation kernel size")
    p.add_argument("--buffer_size", type=int, default=20,
                   help="Temporal background buffer length (frames)")
    p.add_argument("--fps", type=float, default=24.0,
                   help="Output FPS (used when input is a frame folder)")
    p.add_argument("--save_masks", action="store_true",
                   help="Save per-frame predicted mask PNGs")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    stats = process_video(
        input_path=args.input,
        output_path=args.output,
        model_type=args.model,
        yolo_weights=args.weights,
        motion_threshold=args.motion_threshold,
        dilation_size=args.dilation,
        buffer_size=args.buffer_size,
        fps=args.fps,
        save_masks=args.save_masks,
    )
    total_removed = sum(stats["n_removed_objects"])
    print(f"[DONE] Total dynamic-object detections removed: {total_removed}")
"""
Part 3: SAM3 (Text-Prompted) + ProPainter
AIAA 3201 - Introduction to Computer Vision, Spring 2026

SAM3 Key advantage over SAM2:
  - Accepts TEXT prompts ("person", "tennis racket", "tennis ball")
  - Concept-aware: segments ALL instances of a concept across the video
  - No YOLO needed → no COCO category limitation
  - Can detect small objects like tennis balls via concept understanding

Pipeline:
  Text prompt → SAM3 video predictor → masks for all frames → ProPainter

Usage:
  # tennis (text prompt covers racket + ball + person)
  CUDA_VISIBLE_DEVICES=1 python part3_v2_0/part3_sam3_pipeline.py \
      --frames    data/Project3/tennis \
      --output    results/part3_v2_0/tennis_part3_v2_0_propainter.mp4 \
      --mask_output_dir mask/part3_v2_0/tennis \
      --prompt    "person" \
      --prompt    "tennis racket" \
      --prompt    "tennis ball" \
      --model_dir weights/modelscope_sam3 \
      --gt_masks  data/Project3/tennis_mask \
      --propainter_dir ProPainter --fp16

  # bmx-trees
  CUDA_VISIBLE_DEVICES=1 python part3_v2_0/part3_sam3_pipeline.py \
      --frames    data/Project3/bmx-trees \
      --output    results/part3_v2_0/bmx_part3_v2_0_propainter.mp4 \
      --mask_output_dir mask/part3_v2_0/bmx \
      --prompt    "person" \
      --prompt    "bicycle" \
      --model_dir weights/modelscope_sam3 \
      --gt_masks  data/Project3/bmx-trees_mask \
      --propainter_dir ProPainter --fp16

  # wild video
  CUDA_VISIBLE_DEVICES=1 python part3_v2_0/part3_sam3_pipeline.py \
      --frames    data/Project3/wild_video/frames \
      --output    results/part3_v2_0/wild_part3_v2_0_propainter.mp4 \
      --mask_output_dir mask/part3_v2_0/wild \
      --prompt    "person" \
      --prompt    "hat" \
      --model_dir weights/modelscope_sam3 \
      --propainter_dir ProPainter --fp16
"""

import os, sys, cv2, numpy as np, argparse, subprocess, shutil
from pathlib import Path
from typing import List, Optional


# ─────────────────────────────────────────────
# I/O helpers
# ─────────────────────────────────────────────

def load_sorted_paths(folder: str) -> List[Path]:
    p = Path(folder).resolve()
    if not p.exists():
        raise FileNotFoundError(f"Folder not found: {folder}")
    paths = sorted(
        [f for f in p.iterdir()
         if f.suffix.lower() in (".jpg", ".jpeg", ".png")],
        key=lambda f: f.name)
    if not paths:
        raise FileNotFoundError(f"No images in: {folder}")
    return paths


def prepare_jpg_frames(src_dir: str, dst_dir: str) -> List[Path]:
    """SAM3 video predictor requires JPEG frames."""
    src_paths = load_sorted_paths(src_dir)
    os.makedirs(dst_dir, exist_ok=True)
    for i, src in enumerate(src_paths):
        dst = Path(dst_dir) / f"{i:05d}.jpg"
        if not dst.exists():
            img = cv2.imread(str(src))
            cv2.imwrite(str(dst), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(f"[INFO] {len(src_paths)} frames → {dst_dir}")
    return sorted(Path(dst_dir).glob("*.jpg"))


def copy_video_result(results_dir: str, output_path: str):
    base = Path(results_dir)
    for search in [base, base/"frames", base/"frames"/"frames"]:
        mp4 = search / "inpaint_out.mp4"
        if mp4.exists():
            shutil.copy2(str(mp4), output_path)
            print(f"[INFO] Result saved: {output_path}")
            return
    raise FileNotFoundError(
        f"inpaint_out.mp4 not found under: {results_dir}")


def copy_mask_result(src_dir: str, dst_dir: str):
    src = Path(src_dir)
    dst = Path(dst_dir)
    if not src.exists():
        raise FileNotFoundError(f"Mask folder not found: {src_dir}")
    dst.mkdir(parents=True, exist_ok=True)
    for p in sorted(src.glob("*.png")):
        shutil.copy2(str(p), str(dst / p.name))
    print(f"[INFO] Final masks saved: {dst}")


# ─────────────────────────────────────────────
# SAM3 video segmentation with text prompts
# ─────────────────────────────────────────────

def run_sam3_video(frames_dir: str,
                    text_prompts: List[str],
                    masks_out_dir: str,
                    model_dir: str,
                    dilation: int = 10,
                    device: str = "cuda",
                    score_threshold: float = 0.35,
                    mask_threshold: float = 0.5,
                    min_area: int = 16,
                    min_area_ratio: float = 0.00008,
                    max_area_ratio: float = 0.45,
                    max_components: int = 8,
                    max_instances_per_prompt: int = 4,
                    temporal_radius: int = 15,
                    denoise: bool = True) -> int:
    """
    Use SAM3 video predictor with text prompts to segment all frames.

    SAM3 text prompt → finds ALL instances of each concept → propagates across video.
    This is the key improvement over SAM2: no YOLO needed, no COCO limitation.

    Args:
        frames_dir:    Folder of JPG frames (sorted).
        text_prompts:  List of text concepts, e.g. ["person", "tennis racket", "tennis ball"].
        masks_out_dir: Where to save per-frame binary masks.
        model_dir:     Path to modelscope SAM3 weights folder.
        dilation:      Mask dilation kernel size.
        device:        "cuda" or "cpu".
    """
    import torch

    frame_paths = sorted(Path(frames_dir).glob("*.jpg"), key=lambda f: f.name)
    if not frame_paths:
        raise FileNotFoundError(f"No JPG frames in: {frames_dir}")
    first = cv2.imread(str(frame_paths[0]))
    H, W  = first.shape[:2]
    N     = len(frame_paths)
    os.makedirs(masks_out_dir, exist_ok=True)

    print(f"[INFO] SAM3 video segmentation: {N} frames, prompts={text_prompts}")

    # ── Load SAM3 via transformers ──────────────
    try:
        from sam3.model_builder import build_sam3_video_predictor
        print(f"[INFO] Loading SAM3 from sam3 package ...")
        video_predictor = build_sam3_video_predictor(
            model_path=model_dir)
    except ImportError:
        # Fallback: load via transformers directly
        print(f"[INFO] Loading SAM3 via transformers from: {model_dir}")
        try:
            from transformers import Sam3VideoModel, Sam3Processor
            # Try transformers-based loading
            _run_sam3_via_transformers(
                frames_dir, text_prompts, masks_out_dir,
                model_dir, dilation, device, H, W, N,
                score_threshold=score_threshold,
                mask_threshold=mask_threshold,
                min_area=min_area,
                min_area_ratio=min_area_ratio,
                max_area_ratio=max_area_ratio,
                max_components=max_components,
                max_instances_per_prompt=max_instances_per_prompt,
                temporal_radius=temporal_radius,
                denoise=denoise)
            return N
        except Exception as e:
            print(f"[ERROR] transformers loading failed: {e}")
            raise

    # ── Run SAM3 video predictor ────────────────
    all_masks = np.zeros((N, H, W), dtype=np.uint8)

    for prompt in text_prompts:
        print(f"[INFO] Processing prompt: '{prompt}' ...")
        try:
            # Start session with video folder
            resp = video_predictor.handle_request(dict(
                type="start_session",
                resource_path=str(Path(frames_dir).resolve()),
            ))
            session_id = resp["session_id"]

            # Add text prompt on frame 0
            resp = video_predictor.handle_request(dict(
                type="add_prompt",
                session_id=session_id,
                frame_index=0,
                text=prompt,
            ))

            # Propagate through video
            resp = video_predictor.handle_request(dict(
                type="propagate",
                session_id=session_id,
            ))

            # Collect masks from all frames
            if "frame_masks" in resp:
                for frame_idx, mask_data in resp["frame_masks"].items():
                    idx = int(frame_idx)
                    if idx < N:
                        if isinstance(mask_data, np.ndarray):
                            m = (mask_data > 0).astype(np.uint8)
                        else:
                            m = (np.array(mask_data) > 0).astype(np.uint8)
                        if m.shape == (H, W):
                            all_masks[idx] = np.maximum(all_masks[idx], m)

            # Close session
            video_predictor.handle_request(dict(
                type="close_session",
                session_id=session_id,
            ))
            print(f"  [OK] '{prompt}' propagated")

        except Exception as e:
            print(f"  [WARN] Prompt '{prompt}' failed: {e}")
            print(f"         Skipping this prompt.")
            continue

    # ── Post-process and save masks ─────────────
    _save_masks(
        all_masks, masks_out_dir, dilation,
        min_area=min_area,
        min_area_ratio=min_area_ratio,
        max_components=max_components,
        temporal_radius=temporal_radius,
        denoise=denoise,
        frame_paths=frame_paths,
        text_prompts=text_prompts)
    return N


def _run_sam3_via_transformers(frames_dir, text_prompts, masks_out_dir,
                                model_dir, dilation, device, H, W, N,
                                score_threshold=0.35,
                                mask_threshold=0.5,
                                min_area=16,
                                min_area_ratio=0.00008,
                                max_area_ratio=0.45,
                                max_components=8,
                                max_instances_per_prompt=4,
                                temporal_radius=15,
                                denoise=True):
    """
    Fallback: use SAM3 via HuggingFace transformers API.
    Runs per-frame (image mode) since video API may differ.
    """
    import torch
    from transformers import Sam3Processor, Sam3Model
    from PIL import Image

    print(f"[INFO] Loading SAM3 model (transformers) ...")
    model = Sam3Model.from_pretrained(
        model_dir,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        local_files_only=True,
    ).to(device)
    processor = Sam3Processor.from_pretrained(
        model_dir, local_files_only=True)
    model.eval()
    print(f"[INFO] SAM3 loaded on {device}")

    frame_paths = sorted(Path(frames_dir).glob("*.jpg"), key=lambda f: f.name)
    all_masks = np.zeros((N, H, W), dtype=np.uint8)
    tennis_ball_masks = np.zeros((N, H, W), dtype=np.uint8)
    min_area_px = max(int(min_area), int(round(H * W * float(min_area_ratio))))
    max_area_px = int(round(H * W * float(max_area_ratio)))
    tennis_scene = _is_tennis_scene(text_prompts)
    print(
        f"[INFO] Instance filters: score>={score_threshold:.2f}, "
        f"mask>={mask_threshold:.2f}, area=[{min_area_px}, {max_area_px}] px, "
        f"max_instances_per_prompt={max_instances_per_prompt}")

    for i, fp in enumerate(frame_paths):
        image = Image.open(str(fp)).convert("RGB")
        frame_mask = np.zeros((H, W), dtype=np.uint8)

        for prompt in text_prompts:
            is_ball_prompt = "ball" in prompt.lower()
            prompt_score_threshold = (
                min(score_threshold, 0.20)
                if tennis_scene and is_ball_prompt else score_threshold)
            prompt_min_area_px = (
                max(3, int(round(H * W * 0.00001)))
                if tennis_scene and is_ball_prompt else min_area_px)
            prompt_max_area_px = (
                min(max_area_px, max(260, int(round(H * W * 0.003))))
                if tennis_scene and is_ball_prompt else max_area_px)
            prompt_max_instances = (
                max(max_instances_per_prompt, 12)
                if tennis_scene and is_ball_prompt else max_instances_per_prompt)
            with torch.no_grad():
                inputs = processor(
                    images=image,
                    text=prompt,
                    return_tensors="pt"
                ).to(device)
                outputs = model(**inputs)

            try:
                result = processor.post_process_instance_segmentation(
                    outputs,
                    threshold=prompt_score_threshold,
                    mask_threshold=mask_threshold,
                    target_sizes=[(H, W)]
                )[0]
            except Exception as e:
                print(f"  [WARN] post-process failed on frame {i}, prompt='{prompt}': {e}")
                continue

            selected = _select_sam3_instances(
                result,
                H=H,
                W=W,
                min_area_px=prompt_min_area_px,
                max_area_px=prompt_max_area_px,
                max_instances=prompt_max_instances)
            if tennis_scene and is_ball_prompt:
                tennis_ball_masks[i] = np.maximum(tennis_ball_masks[i], selected)
            else:
                frame_mask = np.maximum(frame_mask, selected)

        all_masks[i] = frame_mask

        if (i+1) % 10 == 0 or i == N-1:
            cov = 100 * all_masks[i].mean()
            print(f"  [{i+1:>3}/{N}] mask coverage: {cov:.1f}%")

    _save_masks(
        all_masks, masks_out_dir, dilation,
        min_area=min_area,
        min_area_ratio=min_area_ratio,
        max_components=max_components,
        temporal_radius=temporal_radius,
        denoise=denoise,
        frame_paths=frame_paths,
        text_prompts=text_prompts,
        tennis_ball_masks=tennis_ball_masks)


def _select_sam3_instances(result: dict,
                           H: int,
                           W: int,
                           min_area_px: int,
                           max_area_px: int,
                           max_instances: int) -> np.ndarray:
    """Merge only confident, plausible SAM3 instances for one prompt."""
    masks = result.get("masks", None)
    if masks is None or len(masks) == 0:
        return np.zeros((H, W), dtype=np.uint8)

    scores = result.get("scores", None)
    if scores is None:
        order = list(range(len(masks)))
    else:
        scores_np = scores.detach().float().cpu().numpy()
        order = list(np.argsort(-scores_np))

    combined = np.zeros((H, W), dtype=np.uint8)
    kept = 0
    for idx in order:
        m = masks[idx]
        if hasattr(m, "detach"):
            m = m.detach().cpu().numpy()
        else:
            m = np.asarray(m)
        if m.shape != (H, W):
            m = cv2.resize(m.astype(np.float32), (W, H),
                           interpolation=cv2.INTER_NEAREST)
        m = (m > 0).astype(np.uint8)
        area = int(m.sum())
        if area < min_area_px or area > max_area_px:
            continue
        combined = np.maximum(combined, m)
        kept += 1
        if kept >= max_instances:
            break
    return combined


def _is_tennis_scene(text_prompts: List[str]) -> bool:
    joined = " ".join(text_prompts).lower()
    return any(k in joined for k in ("tennis", "racket", "sports ball"))


def _filter_components(mask: np.ndarray,
                       min_area_px: int,
                       max_components: int,
                       context_pad_px: Optional[int] = None) -> np.ndarray:
    """
    Remove scattered components while preserving target-adjacent small objects.

    SAM3 text prompts can produce small false positives far from the target. We
    first identify large/core components, keep a padded context region around
    them, then retain only plausible components inside that region.
    """
    mask = (mask > 0).astype(np.uint8)
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, 8)
    if n <= 1:
        return mask

    H, W = mask.shape
    areas = stats[1:, cv2.CC_STAT_AREA]
    largest = int(areas.max()) if len(areas) else 0
    if largest < min_area_px:
        return np.zeros_like(mask)

    core_min = max(min_area_px * 4, int(round(largest * 0.015)))
    core_ids = [idx for idx in range(1, n)
                if stats[idx, cv2.CC_STAT_AREA] >= core_min]
    if not core_ids:
        core_ids = [int(np.argmax(areas)) + 1]

    pad = context_pad_px
    if pad is None:
        pad = max(48, int(round(0.14 * max(H, W))))

    x1, y1, x2, y2 = W, H, 0, 0
    for idx in core_ids:
        x, y, w, h, _ = stats[idx]
        x1 = min(x1, x)
        y1 = min(y1, y)
        x2 = max(x2, x + w)
        y2 = max(y2, y + h)
    x1 = max(0, x1 - pad)
    y1 = max(0, y1 - pad)
    x2 = min(W, x2 + pad)
    y2 = min(H, y2 + pad)

    candidates = []
    for idx in range(1, n):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area < min_area_px:
            continue
        cx, cy = centroids[idx]
        in_context = x1 <= cx <= x2 and y1 <= cy <= y2
        if idx in core_ids or in_context:
            candidates.append((area, idx))

    candidates.sort(reverse=True)
    out = np.zeros_like(mask)
    for _, idx in candidates[:max_components]:
        out[labels == idx] = 1
    return out


def _temporal_filter(masks: np.ndarray,
                     min_area_px: int,
                     radius: int) -> np.ndarray:
    """Drop one-frame flicker components unless they are large enough."""
    if len(masks) <= 1 or radius <= 0:
        return masks
    N, H, W = masks.shape
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (radius, radius))
    filtered = np.zeros_like(masks)
    large_area = max(min_area_px * 10, int(round(H * W * 0.002)))

    for i in range(N):
        neighbor = np.zeros((H, W), dtype=np.uint8)
        if i > 0:
            neighbor = np.maximum(neighbor, masks[i - 1])
        if i + 1 < N:
            neighbor = np.maximum(neighbor, masks[i + 1])
        if neighbor.any():
            neighbor = cv2.dilate(neighbor, kernel)

        n, labels, stats, _ = cv2.connectedComponentsWithStats(
            masks[i].astype(np.uint8), 8)
        out = np.zeros((H, W), dtype=np.uint8)
        for idx in range(1, n):
            area = int(stats[idx, cv2.CC_STAT_AREA])
            comp = labels == idx
            if area >= large_area or (neighbor.any() and np.any(neighbor[comp])):
                out[comp] = 1
        filtered[i] = out
    return filtered


def _load_video_frames_for_masks(frame_paths: List[Path],
                                 H: int,
                                 W: int) -> np.ndarray:
    frames = []
    for fp in frame_paths:
        img = cv2.imread(str(fp))
        if img is None:
            raise FileNotFoundError(f"Frame not readable: {fp}")
        if img.shape[:2] != (H, W):
            img = cv2.resize(img, (W, H), interpolation=cv2.INTER_LINEAR)
        frames.append(img)
    return np.stack(frames, axis=0)


def _largest_component(mask: np.ndarray) -> tuple[np.ndarray, Optional[tuple[int, int, int, int]]]:
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), 8)
    if n <= 1:
        return np.zeros_like(mask, dtype=np.uint8), None
    cid = int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) + 1
    x, y, w, h, _ = stats[cid]
    return (labels == cid).astype(np.uint8), (int(x), int(y), int(w), int(h))


def _build_tennis_ball_mask(base_masks: np.ndarray,
                            tennis_ball_masks: Optional[np.ndarray]) -> np.ndarray:
    """
    Expand and temporally pad tiny tennis-ball detections.

    ProPainter often leaves a high-speed ball behind when the mask only covers
    the exact 5-10 px object. A slightly larger, temporally persistent disk is
    much more reliable for inpainting.
    """
    N, H, W = base_masks.shape
    seeds = np.zeros_like(base_masks, dtype=np.uint8)
    if tennis_ball_masks is not None and tennis_ball_masks.shape == base_masks.shape:
        seeds = np.maximum(seeds, (tennis_ball_masks > 0).astype(np.uint8))

    # Keep any tiny isolated SAM3 components from the final person/racket mask.
    for i in range(N):
        n, labels, stats, _ = cv2.connectedComponentsWithStats(
            base_masks[i].astype(np.uint8), 8)
        if n <= 1:
            continue
        largest = int(stats[1:, cv2.CC_STAT_AREA].max())
        for cid in range(1, n):
            x, y, w, h, area = stats[cid]
            if area == largest:
                continue
            if 4 <= area <= 350 and w <= 30 and h <= 30 and 18 <= y <= H - 18:
                seeds[i][labels == cid] = 1

    # Drop low-threshold ball prompt noise unless it is temporally supported.
    stable = np.zeros_like(seeds)
    for i in range(N):
        n, labels, stats, centroids = cv2.connectedComponentsWithStats(
            seeds[i].astype(np.uint8), 8)
        if n <= 1:
            continue
        prev_centers, next_centers = [], []
        for j, centers in ((i - 1, prev_centers), (i + 1, next_centers)):
            if 0 <= j < N:
                nn, ll, ss, cc = cv2.connectedComponentsWithStats(
                    seeds[j].astype(np.uint8), 8)
                for cid2 in range(1, nn):
                    x2, y2, w2, h2, area2 = ss[cid2]
                    if 3 <= area2 <= 260 and w2 <= 24 and h2 <= 24:
                        centers.append(cc[cid2])
        for cid in range(1, n):
            x, y, w, h, area = stats[cid]
            if not (3 <= area <= 260 and w <= 24 and h <= 24):
                continue
            center = centroids[cid]
            neighbor_ok = any(np.linalg.norm(center - c) <= 75
                              for c in prev_centers + next_centers)
            near_person = False
            person, bbox = _largest_component(base_masks[i])
            if bbox is not None:
                bx, by, bw, bh = bbox
                cx, cy = center
                near_person = (
                    bx - 90 <= cx <= bx + bw + 140
                    and by - 90 <= cy <= by + bh + 70)
            if neighbor_ok or near_person:
                stable[i][labels == cid] = 1

    out = np.zeros_like(base_masks, dtype=np.uint8)
    for i in range(N):
        n, labels, stats, centroids = cv2.connectedComponentsWithStats(
            stable[i].astype(np.uint8), 8)
        for cid in range(1, n):
            x, y, w, h, area = stats[cid]
            if not (3 <= area <= 260 and w <= 24 and h <= 24):
                continue
            cx, cy = centroids[cid]
            radius = min(14, max(9, int(round(max(w, h) * 0.45)) + 5))
            for j in range(max(0, i - 1), min(N, i + 2)):
                cv2.circle(out[j], (int(round(cx)), int(round(cy))),
                           radius, 1, -1)
    return out


def _build_tennis_shadow_mask(base_masks: np.ndarray,
                              frames: np.ndarray) -> np.ndarray:
    """Estimate the moving player shadow near the lower body on the court."""
    N, H, W = base_masks.shape
    bg = np.median(frames.astype(np.float32), axis=0).astype(np.uint8)
    bg_gray = cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY)
    shadow_masks = np.zeros_like(base_masks, dtype=np.uint8)
    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 5))
    dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 3))

    for i in range(N):
        person, bbox = _largest_component(base_masks[i])
        if bbox is None:
            continue
        x, y, w, h = bbox
        gray = cv2.cvtColor(frames[i], cv2.COLOR_BGR2GRAY)
        darker_than_bg = bg_gray.astype(np.int16) - gray.astype(np.int16)

        roi = np.zeros((H, W), dtype=np.uint8)
        x1 = max(0, x - 55)
        x2 = min(W, x + w + 90)
        y1 = max(int(0.38 * H), y + int(0.55 * h))
        y2 = min(H, y + h + 32)
        roi[y1:y2, x1:x2] = 1

        lower_body_context = np.zeros((H, W), dtype=np.uint8)
        lower_body_context[
            max(0, y + int(0.50 * h)):min(H, y + h + 14),
            max(0, x - 45):min(W, x + w + 80)
        ] = 1

        person_d = cv2.dilate(
            person, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
        cand = ((darker_than_bg > 12)
                & (roi > 0)
                & (lower_body_context > 0)
                & (person_d == 0)).astype(np.uint8)
        cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, open_kernel)
        cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, close_kernel)

        n, labels, stats, _ = cv2.connectedComponentsWithStats(cand, 8)
        out = np.zeros((H, W), dtype=np.uint8)
        for cid in range(1, n):
            xx, yy, ww, hh, area = stats[cid]
            if 20 <= area <= 1200 and yy >= y + int(0.45 * h):
                out[labels == cid] = 1
        if out.any():
            out = cv2.dilate(out, dilate_kernel)
        shadow_masks[i] = out
    return shadow_masks


def _augment_tennis_masks(processed: np.ndarray,
                          frame_paths: Optional[List[Path]],
                          tennis_ball_masks: Optional[np.ndarray]) -> np.ndarray:
    if frame_paths is None:
        return processed
    N, H, W = processed.shape
    frames = _load_video_frames_for_masks(frame_paths, H, W)
    ball = _build_tennis_ball_mask(processed, tennis_ball_masks)
    shadow = _build_tennis_shadow_mask(processed, frames)
    print(
        f"[INFO] Tennis refinement coverage: "
        f"ball +{100.0 * float(ball.mean()):.2f}%, "
        f"shadow +{100.0 * float(shadow.mean()):.2f}%")
    return np.maximum(processed, np.maximum(ball, shadow)).astype(np.uint8)


def _postprocess_masks(all_masks: np.ndarray,
                       dilation: int,
                       min_area: int,
                       min_area_ratio: float,
                       max_components: int,
                       temporal_radius: int,
                       denoise: bool) -> np.ndarray:
    masks = (all_masks > 0).astype(np.uint8)
    if not denoise:
        processed = masks
    else:
        _, H, W = masks.shape
        min_area_px = max(int(min_area), int(round(H * W * float(min_area_ratio))))
        processed = np.stack([
            _filter_components(m, min_area_px, max_components)
            for m in masks
        ])
        processed = _temporal_filter(processed, min_area_px, temporal_radius)
        close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        processed = np.stack([
            cv2.morphologyEx(m, cv2.MORPH_CLOSE, close_kernel) if m.any() else m
            for m in processed
        ])

    if dilation > 0:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (dilation, dilation))
        processed = np.stack([
            cv2.dilate(m, kernel) if m.any() else m
            for m in processed
        ])

    if denoise:
        _, H, W = processed.shape
        min_area_px = max(int(min_area), int(round(H * W * float(min_area_ratio))))
        processed = np.stack([
            _filter_components(m, min_area_px, max_components)
            for m in processed
        ])
    return processed.astype(np.uint8)


def _save_masks(all_masks: np.ndarray,
                masks_out_dir: str,
                dilation: int,
                min_area: int = 16,
                min_area_ratio: float = 0.00008,
                max_components: int = 8,
                temporal_radius: int = 15,
                denoise: bool = True,
                frame_paths: Optional[List[Path]] = None,
                text_prompts: Optional[List[str]] = None,
                tennis_ball_masks: Optional[np.ndarray] = None):
    """Save (N,H,W) uint8 masks as white-on-black PNGs."""
    processed = _postprocess_masks(
        all_masks,
        dilation=dilation,
        min_area=min_area,
        min_area_ratio=min_area_ratio,
        max_components=max_components,
        temporal_radius=temporal_radius,
        denoise=denoise)
    if text_prompts and _is_tennis_scene(text_prompts):
        processed = _augment_tennis_masks(
            processed,
            frame_paths=frame_paths,
            tennis_ball_masks=tennis_ball_masks)
    before = 100.0 * float((all_masks > 0).mean())
    after = 100.0 * float(processed.mean())
    print(f"[INFO] Mask post-process coverage: {before:.2f}% -> {after:.2f}%")
    for i, out in enumerate(processed):
        cv2.imwrite(
            os.path.join(masks_out_dir, f"{i:05d}.png"),
            out * 255)
    print(f"[INFO] {len(processed)} masks saved: {masks_out_dir}")


# ─────────────────────────────────────────────
# Mask quality evaluation
# ─────────────────────────────────────────────

def eval_masks(pred_dir: str, gt_dir: str, label: str = "") -> dict:
    pred_paths = sorted(Path(pred_dir).glob("*.png"),  key=lambda f: f.name)
    gt_paths   = sorted(Path(gt_dir).glob("*.png"),    key=lambda f: f.name)
    n = min(len(pred_paths), len(gt_paths))
    ious = []
    for pp, gp in zip(pred_paths[:n], gt_paths[:n]):
        pred = cv2.imread(str(pp), cv2.IMREAD_GRAYSCALE)
        gt   = cv2.imread(str(gp), cv2.IMREAD_GRAYSCALE)
        if pred.shape != gt.shape:
            pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]))
        pb = (pred > 127).astype(bool)
        gb = (gt   > 127).astype(bool)
        inter = (pb & gb).sum()
        union = (pb | gb).sum()
        ious.append(float(inter)/float(union) if union > 0 else 1.0)
    jm = float(np.mean(ious))
    jr = float(np.mean([v > 0.5 for v in ious]))
    tag = f" [{label}]" if label else ""
    print(f"\n[Mask Quality]{tag}")
    print(f"  J_M : {jm:.4f}")
    print(f"  J_R : {jr:.4f}")
    print(f"  n   : {n} frames")
    return {"J_M": jm, "J_R": jr}


# ─────────────────────────────────────────────
# ProPainter
# ─────────────────────────────────────────────

def run_propainter(frames_dir: str, masks_dir: str,
                   output_dir: str, propainter_dir: str,
                   fp16: bool = False):
    pp = Path(propainter_dir).resolve()
    frames_dir = str(Path(frames_dir).resolve())
    masks_dir  = str(Path(masks_dir).resolve())
    output_dir = str(Path(output_dir).resolve())
    os.makedirs(output_dir, exist_ok=True)

    sample = cv2.imread(
        str(next(Path(frames_dir).glob("*.jpg"))))
    H, W = sample.shape[:2]

    cmd = [sys.executable,
           str(pp / "inference_propainter.py"),
           "--video",  frames_dir,
           "--mask",   masks_dir,
           "--output", output_dir,
           "--width",  str(W),
           "--height", str(H),
           "--ref_stride",      "10",
           "--neighbor_length", "10",
           "--subvideo_length", "80"]
    if fp16:
        cmd.append("--fp16")

    print(f"[INFO] Running ProPainter ...")
    subprocess.run(cmd, check=True)
    print(f"[INFO] ProPainter done.")


# ─────────────────────────────────────────────
# Main pipeline
# ─────────────────────────────────────────────

def run(frames_dir: str,
        output_path: str,
        text_prompts: List[str],
        model_dir: str,
        propainter_dir: str,
        gt_masks_dir: Optional[str] = None,
        dilation: int = 10,
        fp16: bool = False,
        tmp_dir: str = "tmp_part3_sam3",
        device: str = "cuda",
        score_threshold: float = 0.35,
        mask_threshold: float = 0.5,
        min_area: int = 16,
        min_area_ratio: float = 0.00008,
        max_area_ratio: float = 0.45,
        max_components: int = 8,
        max_instances_per_prompt: int = 4,
        temporal_radius: int = 15,
        denoise: bool = True,
        mask_output_dir: Optional[str] = None,
        cleanup_tmp: bool = False):

    scene      = Path(frames_dir).name
    tmp        = Path(tmp_dir) / scene
    frames_pp  = str(tmp / "frames")
    masks_pp   = str(tmp / "masks")
    results_pp = str(tmp / "results")
    os.makedirs(str(tmp), exist_ok=True)
    os.makedirs("results", exist_ok=True)

    # Step 1: Prepare JPG frames
    print("\n[Step 1] Preparing frames ...")
    prepare_jpg_frames(frames_dir, frames_pp)

    # Step 2: SAM3 text-prompted segmentation
    print(f"\n[Step 2] SAM3 segmentation, prompts={text_prompts} ...")
    run_sam3_video(
        frames_dir=frames_pp,
        text_prompts=text_prompts,
        masks_out_dir=masks_pp,
        model_dir=model_dir,
        dilation=dilation,
        device=device,
        score_threshold=score_threshold,
        mask_threshold=mask_threshold,
        min_area=min_area,
        min_area_ratio=min_area_ratio,
        max_area_ratio=max_area_ratio,
        max_components=max_components,
        max_instances_per_prompt=max_instances_per_prompt,
        temporal_radius=temporal_radius,
        denoise=denoise)

    final_mask_dir = mask_output_dir or str(Path("mask") / "part3_v2_0" / scene)
    copy_mask_result(masks_pp, final_mask_dir)

    # Step 3: Evaluate mask quality
    if gt_masks_dir and Path(gt_masks_dir).exists():
        print(f"\n[Step 3] Mask quality evaluation ...")
        eval_masks(masks_pp, gt_masks_dir, label=f"{scene} SAM3")
    else:
        print("\n[Step 3] Skipping mask eval (no --gt_masks)")

    # Step 4: ProPainter
    print(f"\n[Step 4] ProPainter inpainting ...")
    run_propainter(frames_pp, masks_pp, results_pp,
                   propainter_dir, fp16=fp16)

    # Step 5: Copy result video
    print(f"\n[Step 5] Saving output video ...")
    copy_video_result(results_pp, output_path)

    if cleanup_tmp:
        shutil.rmtree(str(tmp), ignore_errors=True)
        print(f"[INFO] Temporary workspace removed: {tmp}")

    print(f"\n[DONE] Part 3 SAM3 → {output_path}")


# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────

if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="Part 3: SAM3 text-prompted segmentation + ProPainter\n"
                    "  SAM3 accepts text prompts (concept-aware), no YOLO needed.")
    p.add_argument("--frames",   required=True,
                   help="Input frame folder")
    p.add_argument("--output",   required=True,
                   help="Output .mp4 path")
    p.add_argument("--prompt",   required=True, action="append",
                   dest="prompts",
                   help="Text prompt (repeat for multiple concepts). "
                        "e.g. --prompt 'person' --prompt 'tennis racket'")
    p.add_argument("--model_dir",required=True,
                   help="Path to SAM3 weights folder "
                        "(e.g. weights/modelscope_sam3)")
    p.add_argument("--propainter_dir", default="ProPainter")
    p.add_argument("--gt_masks", default=None,
                   help="GT mask folder for J_M/J_R evaluation")
    p.add_argument("--dilation", type=int,   default=1)
    p.add_argument("--score_threshold", type=float, default=0.35,
                   help="SAM3 instance score threshold. Increase to reduce false positives.")
    p.add_argument("--mask_threshold", type=float, default=0.5,
                   help="SAM3 mask binarization threshold.")
    p.add_argument("--min_area", type=int, default=16,
                   help="Minimum connected-component area in pixels.")
    p.add_argument("--min_area_ratio", type=float, default=0.00008,
                   help="Minimum connected-component area as image-area ratio.")
    p.add_argument("--max_area_ratio", type=float, default=0.45,
                   help="Reject one SAM3 instance if it covers more than this image-area ratio.")
    p.add_argument("--max_components", type=int, default=8,
                   help="Maximum connected components retained per frame after denoising.")
    p.add_argument("--max_instances_per_prompt", type=int, default=4,
                   help="Maximum SAM3 instances retained for each text prompt on each frame.")
    p.add_argument("--temporal_radius", type=int, default=15,
                   help="Neighbor dilation radius used by temporal flicker filtering.")
    p.add_argument("--no_denoise", action="store_true",
                   help="Disable connected-component and temporal mask denoising.")
    p.add_argument("--fp16",     action="store_true")
    p.add_argument("--tmp_dir",  default="tmp_part3_sam3")
    p.add_argument("--mask_output_dir", default=None,
                   help="Final mask folder. Defaults to mask/part3_v2_0/<scene>.")
    p.add_argument("--cleanup_tmp", action="store_true",
                   help="Remove the temporary frames/results folder after saving final outputs.")
    p.add_argument("--device",   default="cuda")
    args = p.parse_args()

    run(
        frames_dir=args.frames,
        output_path=args.output,
        text_prompts=args.prompts,
        model_dir=args.model_dir,
        propainter_dir=args.propainter_dir,
        gt_masks_dir=args.gt_masks,
        dilation=args.dilation,
        fp16=args.fp16,
        tmp_dir=args.tmp_dir,
        device=args.device,
        score_threshold=args.score_threshold,
        mask_threshold=args.mask_threshold,
        min_area=args.min_area,
        min_area_ratio=args.min_area_ratio,
        max_area_ratio=args.max_area_ratio,
        max_components=args.max_components,
        max_instances_per_prompt=args.max_instances_per_prompt,
        temporal_radius=args.temporal_radius,
        denoise=not args.no_denoise,
        mask_output_dir=args.mask_output_dir,
        cleanup_tmp=args.cleanup_tmp,
    )

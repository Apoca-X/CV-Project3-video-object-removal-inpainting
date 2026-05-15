"""
Part 3 automatic pipeline: GroundingDINO + SAM2 + automatic tennis ball/shadow refinement + ProPainter.

Key design:
  - Main objects (person/racket/bicycle): GroundingDINO on first frame + SAM2 video propagation.
  - Tennis ball: GroundingDINO is run on every N-th frame with a dedicated ball prompt, then candidates are
    filtered by size, temporal motion saliency, and distance to the main foreground mask. No manual mask is used.
  - Tennis shadow: automatically estimated from the propagated player/racket mask using image luminance/HSV cues
    around the foreground region. No manual mask is used.

This is intended as a SAM3-style executable substitute when official SAM3 access is unavailable.
"""

import os, sys, cv2, json, csv, shutil, argparse, subprocess
from pathlib import Path
from typing import List, Tuple, Optional, Dict

import numpy as np


# ------------------------- I/O -------------------------

def load_sorted_paths(folder):
    p = Path(folder).resolve()
    if not p.exists():
        raise FileNotFoundError(f"Folder not found: {folder}")
    paths = sorted([f for f in p.iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png")], key=lambda f: f.name)
    if not paths:
        raise FileNotFoundError(f"No images in: {folder}")
    return paths


def prepare_jpg_frames(src_dir, dst_dir):
    src_paths = load_sorted_paths(src_dir)
    os.makedirs(dst_dir, exist_ok=True)
    for i, src in enumerate(src_paths):
        dst = Path(dst_dir) / f"{i:05d}.jpg"
        if not dst.exists():
            img = cv2.imread(str(src))
            if img is None:
                raise RuntimeError(f"Cannot read frame: {src}")
            cv2.imwrite(str(dst), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(f"[INFO] {len(src_paths)} frames prepared in: {dst_dir}")


def read_frames(frames_dir):
    paths = load_sorted_paths(frames_dir)
    frames = []
    for p in paths:
        img = cv2.imread(str(p))
        if img is None:
            raise RuntimeError(f"Cannot read frame: {p}")
        frames.append(img)
    return frames, paths


def read_masks(mask_dir, n=None):
    paths = sorted(Path(mask_dir).glob("*.png"), key=lambda f: f.name)
    if n is not None:
        paths = paths[:n]
    masks = []
    for p in paths:
        m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if m is None:
            raise RuntimeError(f"Cannot read mask: {p}")
        masks.append((m > 127).astype(np.uint8))
    return masks


def save_masks(masks, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    for i, m in enumerate(masks):
        cv2.imwrite(str(Path(out_dir) / f"{i:05d}.png"), (m > 0).astype(np.uint8) * 255)


def copy_video_result(results_dir, output_path):
    base = Path(results_dir)
    for search in [base, base / "frames", base / "frames" / "frames"]:
        mp4 = search / "inpaint_out.mp4"
        if mp4.exists():
            shutil.copy2(str(mp4), output_path)
            print(f"[INFO] Result saved: {output_path}")
            return
    raise FileNotFoundError(f"inpaint_out.mp4 not found under: {results_dir}")


# ------------------------- utilities -------------------------

def dilate(mask, k, iterations=1):
    if k <= 1:
        return mask.astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    return cv2.dilate(mask.astype(np.uint8), kernel, iterations=iterations)


def close(mask, k):
    if k <= 1:
        return mask.astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel)


def bbox_from_mask(mask, pad=0):
    ys, xs = np.where(mask > 0)
    if xs.size == 0:
        return None
    h, w = mask.shape[:2]
    return max(0, xs.min() - pad), max(0, ys.min() - pad), min(w, xs.max() + 1 + pad), min(h, ys.max() + 1 + pad)


def clamp_box(box, w, h):
    x1, y1, x2, y2 = box
    return [max(0, min(w - 1, int(x1))), max(0, min(h - 1, int(y1))), max(1, min(w, int(x2))), max(1, min(h, int(y2)))]


def box_area(box):
    x1, y1, x2, y2 = box
    return max(0, x2 - x1) * max(0, y2 - y1)


def box_center(box):
    x1, y1, x2, y2 = box
    return ((x1 + x2) * 0.5, (y1 + y2) * 0.5)


def temporal_saliency(frames, idx, box, expand=4):
    h, w = frames[idx].shape[:2]
    x1, y1, x2, y2 = clamp_box([box[0] - expand, box[1] - expand, box[2] + expand, box[3] + expand], w, h)
    if x2 <= x1 or y2 <= y1:
        return 0.0
    cur = cv2.cvtColor(frames[idx][y1:y2, x1:x2], cv2.COLOR_BGR2GRAY).astype(np.float32)
    vals = []
    for j in [idx - 1, idx + 1]:
        if 0 <= j < len(frames):
            other = cv2.cvtColor(frames[j][y1:y2, x1:x2], cv2.COLOR_BGR2GRAY).astype(np.float32)
            vals.append(float(np.mean(np.abs(cur - other))))
    return float(np.mean(vals)) if vals else 0.0


def remove_tiny_false_components(masks, min_area=20, keep_touching_large=True):
    out = []
    for m in masks:
        n, labels, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), 8)
        areas = [stats[i, cv2.CC_STAT_AREA] for i in range(1, n)]
        large = np.zeros_like(m, dtype=np.uint8)
        for i in range(1, n):
            area = stats[i, cv2.CC_STAT_AREA]
            if area >= min_area:
                large[labels == i] = 1
        out.append(large)
    return out


# ------------------------- GroundingDINO -------------------------

def patch_groundingdino_transformers_compat():
    """Patch newer transformers where BertModel no longer exposes get_head_mask."""
    try:
        import inspect
        import torch
        from transformers.models.bert.modeling_bert import BertModel
    except Exception:
        return
    original_extended_mask = BertModel.get_extended_attention_mask

    if "dtype" in inspect.signature(original_extended_mask).parameters:
        def get_extended_attention_mask(self, attention_mask, input_shape, device_or_dtype=None, dtype=None):
            if dtype is None:
                dtype = device_or_dtype if isinstance(device_or_dtype, torch.dtype) else next(self.parameters()).dtype
            return original_extended_mask(self, attention_mask, input_shape, dtype=dtype)

        BertModel.get_extended_attention_mask = get_extended_attention_mask

    if hasattr(BertModel, "get_head_mask"):
        return

    def get_head_mask(self, head_mask, num_hidden_layers, is_attention_chunked=False):
        if head_mask is None:
            return [None] * num_hidden_layers
        if head_mask.dim() == 1:
            head_mask = head_mask.unsqueeze(0).unsqueeze(0).unsqueeze(-1).unsqueeze(-1)
            head_mask = head_mask.expand(num_hidden_layers, -1, -1, -1, -1)
        elif head_mask.dim() == 2:
            head_mask = head_mask.unsqueeze(1).unsqueeze(-1).unsqueeze(-1)
        if is_attention_chunked:
            head_mask = head_mask.unsqueeze(-1)
        return head_mask.to(dtype=next(self.parameters()).dtype)

    BertModel.get_head_mask = get_head_mask


def load_gdino(config_path, weights_path, device="cuda"):
    patch_groundingdino_transformers_compat()
    try:
        from groundingdino.util.inference import load_model
        model = load_model(config_path, weights_path, device=device)
        print(f"[INFO] Grounding DINO loaded on {device}")
        return model
    except ImportError as exc:
        raise ImportError("Grounding DINO not installed. Run: pip install groundingdino-py") from exc


def detect_gdino(model, frame, text_prompt, box_thresh=0.30, txt_thresh=0.25, device="cuda", verbose=True):
    import torch
    from groundingdino.util.inference import predict, load_image
    from groundingdino.util import box_ops

    H, W = frame.shape[:2]
    tmp_path = "/tmp/_gdino_input_auto_part3.jpg"
    cv2.imwrite(tmp_path, frame)
    _, img_t = load_image(tmp_path)

    boxes, logits, phrases = predict(
        model=model,
        image=img_t,
        caption=text_prompt,
        box_threshold=box_thresh,
        text_threshold=txt_thresh,
        device=device,
    )

    if len(boxes) == 0:
        if verbose:
            print("[WARN] Grounding DINO: no objects detected.")
        return [], [], []

    boxes_xyxy = box_ops.box_cxcywh_to_xyxy(boxes)
    boxes_xyxy = boxes_xyxy * torch.tensor([W, H, W, H], dtype=torch.float32)
    bboxes = [clamp_box([int(v) for v in b.tolist()], W, H) for b in boxes_xyxy]
    scores = [float(x) for x in logits.tolist()]

    if verbose:
        print(f"[INFO] Grounding DINO detected {len(bboxes)} objects:")
        for bbox, label, score in zip(bboxes, phrases, scores):
            print(f"  '{label}'  score={score:.3f}  bbox={bbox}")

    return bboxes, phrases, scores


def visualize_detections(frame, bboxes, labels, scores, save_path):
    vis = frame.copy()
    for bbox, label, score in zip(bboxes, labels, scores):
        x1, y1, x2, y2 = bbox
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(vis, f"{label} {score:.2f}", (x1, max(y1 - 5, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    cv2.imwrite(save_path, vis)
    print(f"[INFO] Detection visualization: {save_path}")


# ------------------------- SAM2 propagation -------------------------

def run_sam2_first_frame(frames_dir, bboxes, sam2_ckpt, sam2_cfg, masks_out_dir, dilation=6, device="cuda"):
    import torch
    try:
        from sam2.build_sam import build_sam2_video_predictor
    except ImportError as exc:
        raise ImportError("SAM2 not installed. Run: pip install git+https://github.com/facebookresearch/sam2.git") from exc

    frame_paths = sorted(Path(frames_dir).glob("*.jpg"), key=lambda f: f.name)
    first = cv2.imread(str(frame_paths[0]))
    H, W = first.shape[:2]
    N = len(frame_paths)
    os.makedirs(masks_out_dir, exist_ok=True)

    if not bboxes:
        print("[WARN] No bboxes -> saving empty masks.")
        masks = [np.zeros((H, W), dtype=np.uint8) for _ in range(N)]
        save_masks(masks, masks_out_dir)
        return N

    print(f"[INFO] SAM2 propagating {len(bboxes)} first-frame objects across {N} frames ...")
    predictor = build_sam2_video_predictor(sam2_cfg, sam2_ckpt, device=device)

    with torch.inference_mode():
        state = predictor.init_state(video_path=str(Path(frames_dir).resolve()))
        for obj_id, bbox in enumerate(bboxes):
            x1, y1, x2, y2 = bbox
            predictor.add_new_points_or_box(
                inference_state=state,
                frame_idx=0,
                obj_id=obj_id + 1,
                box=np.array([[x1, y1, x2, y2]], dtype=np.float32),
            )

        all_masks = np.zeros((N, H, W), dtype=np.uint8)
        for frame_idx, obj_ids, mask_logits in predictor.propagate_in_video(state):
            combined = np.zeros((H, W), dtype=np.uint8)
            for ml in mask_logits:
                m = (ml[0].cpu().numpy() > 0.0).astype(np.uint8)
                combined = np.maximum(combined, m)
            all_masks[frame_idx] = combined

    masks = []
    for mask in all_masks:
        out = dilate(mask, dilation) if dilation > 0 and mask.any() else mask
        masks.append(out)
    save_masks(masks, masks_out_dir)
    print(f"[INFO] SAM2 masks saved: {masks_out_dir}")
    return N


# ------------------------- automatic tennis ball -------------------------

def detect_tennis_ball_masks(
    frames,
    base_masks,
    gdino,
    prompt="tennis ball . sports ball .",
    box_thresh=0.18,
    txt_thresh=0.18,
    every=1,
    min_side=3,
    max_side=38,
    min_area=6,
    max_area=1200,
    min_motion=4.5,
    max_per_frame=1,
    radius_scale=0.65,
    device="cuda",
    debug_csv=None,
):
    """Automatic ball detection with model prompt + geometric/motion filtering.

    We do not propagate ball masks because the ball appears briefly and moves fast.
    Instead, detect it per-frame and add a small ellipse/circle mask only to confident frames.
    """
    n = len(frames)
    h, w = frames[0].shape[:2]
    ball_masks = [np.zeros((h, w), dtype=np.uint8) for _ in range(n)]
    rows = []

    print(f"[INFO] Automatic tennis-ball detection: prompt='{prompt}', every={every}")
    for i in range(0, n, max(1, every)):
        bboxes, labels, scores = detect_gdino(
            gdino, frames[i], prompt,
            box_thresh=box_thresh, txt_thresh=txt_thresh,
            device=device, verbose=False,
        )
        candidates = []
        base = base_masks[i] if i < len(base_masks) else np.zeros((h, w), dtype=np.uint8)
        base_d = dilate(base, 35)
        for bbox, label, score in zip(bboxes, labels, scores):
            x1, y1, x2, y2 = bbox
            bw, bh = x2 - x1, y2 - y1
            area = bw * bh
            if bw < min_side or bh < min_side or bw > max_side or bh > max_side:
                keep_reason = "reject_size"
                keep = False
            elif area < min_area or area > max_area:
                keep_reason = "reject_area"
                keep = False
            else:
                motion = temporal_saliency(frames, i, bbox, expand=5)
                cx, cy = box_center(bbox)
                # The tennis ball should either be moving or be close to the player/racket region.
                near_foreground = bool(base_d[int(min(max(cy, 0), h - 1)), int(min(max(cx, 0), w - 1))] > 0)
                # Keep moving tiny object even if not close; reject static background dots.
                keep = motion >= min_motion or (motion >= min_motion * 0.65 and near_foreground)
                keep_reason = "keep" if keep else "reject_low_motion"

            motion = temporal_saliency(frames, i, bbox, expand=5)
            rows.append({
                "frame": i, "label": label, "score": score,
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                "area": area, "motion": motion, "decision": keep_reason,
            })
            if keep:
                candidates.append((float(score) + 0.04 * float(motion), bbox, score, motion, label))

        candidates.sort(reverse=True, key=lambda x: x[0])
        for _, bbox, score, motion, label in candidates[:max_per_frame]:
            x1, y1, x2, y2 = bbox
            cx, cy = int(round((x1 + x2) * 0.5)), int(round((y1 + y2) * 0.5))
            r = max(4, int(round(radius_scale * max(x2 - x1, y2 - y1))))
            cv2.circle(ball_masks[i], (cx, cy), r, 1, -1)
            print(f"  [BALL] frame={i:03d} label='{label}' score={score:.3f} motion={motion:.2f} center=({cx},{cy}) r={r}")

    if debug_csv is not None:
        Path(debug_csv).parent.mkdir(parents=True, exist_ok=True)
        with open(debug_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["frame", "label", "score", "x1", "y1", "x2", "y2", "area", "motion", "decision"])
            writer.writeheader()
            writer.writerows(rows)
        print(f"[INFO] Ball debug CSV saved: {debug_csv}")

    return ball_masks


# ------------------------- automatic tennis shadow -------------------------

def automatic_tennis_shadow_masks(frames, base_masks, seed_radius=75, max_extra_ratio=0.18, dilation=5):
    """Estimate cast-shadow masks automatically from foreground anchor + luminance cues.

    This is not manual annotation: it uses the player/racket mask as a model-derived anchor and finds dark,
    low-saturation court regions spatially associated with the foreground.
    """
    out = []
    print("[INFO] Automatic tennis-shadow refinement enabled.")
    for frame, base in zip(frames, base_masks):
        h, w = base.shape[:2]
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        v = hsv[:, :, 2].astype(np.float32)
        s = hsv[:, :, 1].astype(np.float32)

        bbox = bbox_from_mask(base, pad=0)
        if bbox is None:
            out.append(np.zeros_like(base, dtype=np.uint8))
            continue
        x1, y1, x2, y2 = bbox

        yy = np.arange(h)[:, None]
        lower_court = yy >= int(0.34 * h)
        not_fg = dilate(base, 17) == 0
        court = lower_court & not_fg
        if not np.any(court):
            out.append(np.zeros_like(base, dtype=np.uint8))
            continue

        # Robust darkness threshold from court pixels.
        cv = v[court]
        cs = s[court]
        v_thresh = float(np.percentile(cv, 34))
        s_thresh = float(np.percentile(cs, 88))

        dark = (v < v_thresh) & (s < s_thresh) & lower_court

        # Spatial association: shadow must be connected/near the player/racket area or in the horizontal foot corridor.
        anchor = dilate(base, seed_radius) > 0
        foot_y0 = max(int(0.34 * h), int(y1 + 0.45 * (y2 - y1)))
        foot_y1 = min(h, y2 + int(0.28 * h))
        corridor = np.zeros_like(base, dtype=bool)
        corridor[foot_y0:foot_y1, max(0, x1 - 40):w] = True
        cand = dark & (anchor | corridor)
        cand = close(cand.astype(np.uint8), 13)

        # Keep components that touch the foreground neighborhood or foot corridor; avoid over-masking court lines.
        n, labels, stats, _ = cv2.connectedComponentsWithStats(cand.astype(np.uint8), 8)
        keep = np.zeros_like(base, dtype=np.uint8)
        max_extra = int(max_extra_ratio * h * w)
        anchor_small = dilate(base, 35) > 0
        for comp_id in range(1, n):
            comp = labels == comp_id
            area = int(stats[comp_id, cv2.CC_STAT_AREA])
            if area < 25 or area > max_extra:
                continue
            if np.logical_and(comp, anchor_small).any() or np.logical_and(comp, corridor).sum() > 0:
                keep[comp] = 1

        if dilation > 1 and keep.any():
            keep = dilate(keep, dilation)
        out.append(keep.astype(np.uint8))
    return out


# ------------------------- evaluation -------------------------

def eval_masks(pred_dir, gt_dir):
    pred_paths = sorted(Path(pred_dir).glob("*.png"), key=lambda f: f.name)
    gt_paths = sorted(Path(gt_dir).glob("*.png"), key=lambda f: f.name)
    n = min(len(pred_paths), len(gt_paths))
    ious, recalls, precisions = [], [], []
    for pp, gp in zip(pred_paths[:n], gt_paths[:n]):
        pred = cv2.imread(str(pp), cv2.IMREAD_GRAYSCALE)
        gt = cv2.imread(str(gp), cv2.IMREAD_GRAYSCALE)
        if pred.shape != gt.shape:
            pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_NEAREST)
        pb = pred > 127
        gb = gt > 127
        inter = np.logical_and(pb, gb).sum()
        union = np.logical_or(pb, gb).sum()
        ious.append(float(inter) / float(union) if union > 0 else 1.0)
        recalls.append(float(inter) / float(gb.sum()) if gb.sum() > 0 else 1.0)
        precisions.append(float(inter) / float(pb.sum()) if pb.sum() > 0 else 1.0)
    metrics = {
        "J_M": float(np.mean(ious)) if ious else 0.0,
        "J_R": float(np.mean([v > 0.5 for v in ious])) if ious else 0.0,
        "recall": float(np.mean(recalls)) if recalls else 0.0,
        "precision": float(np.mean(precisions)) if precisions else 0.0,
        "n": n,
    }
    print(json.dumps(metrics, indent=2))
    return metrics


# ------------------------- ProPainter -------------------------

def run_propainter(frames_dir, masks_dir, output_dir, propainter_dir, width=432, height=240, fp16=False, neighbor_length=5, subvideo_length=40):
    pp = Path(propainter_dir).resolve()
    frames_dir = str(Path(frames_dir).resolve())
    masks_dir = str(Path(masks_dir).resolve())
    output_dir = str(Path(output_dir).resolve())
    os.makedirs(output_dir, exist_ok=True)

    cmd = [
        sys.executable, str(pp / "inference_propainter.py"),
        "--video", frames_dir,
        "--mask", masks_dir,
        "--output", output_dir,
        "--width", str(width),
        "--height", str(height),
        "--ref_stride", "10",
        "--neighbor_length", str(neighbor_length),
        "--subvideo_length", str(subvideo_length),
        "--mask_dilation", "2",
    ]
    if fp16:
        cmd.append("--fp16")
    print("[INFO] Running ProPainter ...")
    print("       " + " ".join(cmd))
    subprocess.run(cmd, check=True)
    print("[INFO] ProPainter done.")


# ------------------------- main -------------------------

def run_part3(
    frames_dir,
    output_path,
    text_prompt,
    gdino_config,
    gdino_weights,
    sam2_checkpoint,
    sam2_config,
    propainter_dir,
    gt_masks_dir=None,
    dilation=6,
    box_thresh=0.30,
    txt_thresh=0.25,
    fp16=False,
    tmp_dir="tmp_part3_auto",
    device="cuda",
    auto_tennis_refine=False,
    ball_prompt="tennis ball . sports ball .",
    ball_box_thresh=0.18,
    ball_txt_thresh=0.18,
    ball_every=1,
    ball_min_motion=4.5,
    shadow_refine=True,
    run_inpaint=True,
    neighbor_length=5,
    subvideo_length=40,
):
    scene = Path(frames_dir).name
    tmp = Path(tmp_dir) / scene
    frames_pp = str(tmp / "frames")
    masks_base = str(tmp / "masks_base")
    masks_final = str(tmp / "masks_final")
    results_pp = str(tmp / "results")
    os.makedirs(str(tmp), exist_ok=True)
    os.makedirs("results", exist_ok=True)

    print("\n[Step 1] Preparing frames ...")
    prepare_jpg_frames(frames_dir, frames_pp)
    frames, frame_paths = read_frames(frames_pp)
    H, W = frames[0].shape[:2]

    print(f"\n[Step 2] GroundingDINO main prompt='{text_prompt}' on first frame ...")
    gdino = load_gdino(gdino_config, gdino_weights, device)
    bboxes, labels, scores = detect_gdino(gdino, frames[0], text_prompt, box_thresh=box_thresh, txt_thresh=txt_thresh, device=device)
    visualize_detections(frames[0], bboxes, labels, scores, f"results/{scene}_main_detections.png")

    print("\n[Step 3] SAM2 propagation for main objects ...")
    run_sam2_first_frame(frames_pp, bboxes, sam2_checkpoint, sam2_config, masks_base, dilation=dilation, device=device)
    base_masks = read_masks(masks_base, n=len(frames))
    final_masks = [m.copy() for m in base_masks]

    if auto_tennis_refine:
        print("\n[Step 4] Automatic tennis refinements ...")
        # Clean tiny false positives before adding explicit ball/shadow branches.
        final_masks = remove_tiny_false_components(final_masks, min_area=25)

        ball_masks = detect_tennis_ball_masks(
            frames,
            final_masks,
            gdino,
            prompt=ball_prompt,
            box_thresh=ball_box_thresh,
            txt_thresh=ball_txt_thresh,
            every=ball_every,
            min_motion=ball_min_motion,
            device=device,
            debug_csv=str(tmp / "ball_candidates.csv"),
        )
        final_masks = [np.maximum(m, b).astype(np.uint8) for m, b in zip(final_masks, ball_masks)]

        if shadow_refine:
            shadow_masks = automatic_tennis_shadow_masks(frames, final_masks, seed_radius=75, max_extra_ratio=0.18, dilation=5)
            final_masks = [np.maximum(m, s).astype(np.uint8) for m, s in zip(final_masks, shadow_masks)]

        final_masks = [close(dilate(m, 2), 5).astype(np.uint8) for m in final_masks]
    else:
        print("\n[Step 4] Skipping automatic tennis refinement.")

    save_masks(final_masks, masks_final)
    print(f"[INFO] Final masks saved: {masks_final}")

    if gt_masks_dir and Path(gt_masks_dir).exists():
        print("\n[Step 5] Mask quality:")
        metrics = eval_masks(masks_final, gt_masks_dir)
        with open(tmp / "metrics.json", "w") as f:
            json.dump(metrics, f, indent=2)
    else:
        print("\n[Step 5] Skipping mask eval.")

    if run_inpaint:
        print("\n[Step 6] ProPainter inpainting ...")
        run_propainter(frames_pp, masks_final, results_pp, propainter_dir, width=W, height=H, fp16=fp16, neighbor_length=neighbor_length, subvideo_length=subvideo_length)
        print("\n[Step 7] Saving output video ...")
        copy_video_result(results_pp, output_path)
        print(f"\n[DONE] Part 3 -> {output_path}")
    else:
        print("\n[DONE] Mask-only mode.")
        print(f"       masks: {masks_final}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Part 3 automatic GroundingDINO + SAM2 + tennis ball/shadow refinement + ProPainter")
    p.add_argument("--frames", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--prompt", required=True, help="Main prompt, e.g. 'person . tennis racket .' Do not include tennis ball here for tennis.")
    p.add_argument("--gdino_config", default="weights/GroundingDINO_SwinT_OGC.py")
    p.add_argument("--gdino_weights", default="weights/groundingdino_swint_ogc.pth")
    p.add_argument("--sam2_ckpt", default="sam2.1_hiera_large.pt")
    p.add_argument("--sam2_cfg", default="configs/sam2.1/sam2.1_hiera_l.yaml")
    p.add_argument("--propainter_dir", default="ProPainter")
    p.add_argument("--gt_masks", default=None)
    p.add_argument("--dilation", type=int, default=6)
    p.add_argument("--box_thresh", type=float, default=0.30)
    p.add_argument("--txt_thresh", type=float, default=0.25)
    p.add_argument("--fp16", action="store_true")
    p.add_argument("--tmp_dir", default="tmp_part3_auto")
    p.add_argument("--device", default="cuda")
    p.add_argument("--mask_only", action="store_true")

    p.add_argument("--auto_tennis_refine", action="store_true", help="Enable automatic tennis ball + shadow refinement. No manual masks/points are used.")
    p.add_argument("--ball_prompt", default="tennis ball . sports ball .")
    p.add_argument("--ball_box_thresh", type=float, default=0.18)
    p.add_argument("--ball_txt_thresh", type=float, default=0.18)
    p.add_argument("--ball_every", type=int, default=1)
    p.add_argument("--ball_min_motion", type=float, default=4.5)
    p.add_argument("--no_shadow_refine", action="store_true")
    p.add_argument("--neighbor_length", type=int, default=5)
    p.add_argument("--subvideo_length", type=int, default=40)
    args = p.parse_args()

    run_part3(
        frames_dir=args.frames,
        output_path=args.output,
        text_prompt=args.prompt,
        gdino_config=args.gdino_config,
        gdino_weights=args.gdino_weights,
        sam2_checkpoint=args.sam2_ckpt,
        sam2_config=args.sam2_cfg,
        propainter_dir=args.propainter_dir,
        gt_masks_dir=args.gt_masks,
        dilation=args.dilation,
        box_thresh=args.box_thresh,
        txt_thresh=args.txt_thresh,
        fp16=args.fp16,
        tmp_dir=args.tmp_dir,
        device=args.device,
        auto_tennis_refine=args.auto_tennis_refine,
        ball_prompt=args.ball_prompt,
        ball_box_thresh=args.ball_box_thresh,
        ball_txt_thresh=args.ball_txt_thresh,
        ball_every=args.ball_every,
        ball_min_motion=args.ball_min_motion,
        shadow_refine=not args.no_shadow_refine,
        run_inpaint=not args.mask_only,
        neighbor_length=args.neighbor_length,
        subvideo_length=args.subvideo_length,
    )

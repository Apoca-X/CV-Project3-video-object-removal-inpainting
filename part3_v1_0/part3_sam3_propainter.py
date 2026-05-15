"""
Part 3: Grounding DINO + SAM2 + ProPainter
AIAA 3201 - Introduction to Computer Vision, Spring 2026

Direction A (SAM3 equivalent):
  Replace YOLO bbox prompts with Grounding DINO text-based prompts.
  Mirrors SAM3 concept-aware segmentation using available open-source tools.

Installation:
  pip install groundingdino-py
  pip install git+https://github.com/facebookresearch/sam2.git

Weights (place in weights/ folder):
  wget https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth -O weights/groundingdino_swint_ogc.pth
  wget https://raw.githubusercontent.com/IDEA-Research/GroundingDINO/main/groundingdino/config/GroundingDINO_SwinT_OGC.py -O weights/GroundingDINO_SwinT_OGC.py
  wget https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt

Usage:
  # bmx-trees
  CUDA_VISIBLE_DEVICES=1 python part3_v1_0/part3_sam3_propainter.py \
      --frames   data/Project3/bmx-trees \
      --output   results/part3_v1_0/bmx_part3_v1_0_propainter.mp4 \
      --prompt   "person . bicycle . cyclist ." \
      --gt_masks data/Project3/bmx-trees_mask \
      --propainter_dir ProPainter --fp16

  # tennis
  CUDA_VISIBLE_DEVICES=1 python part3_v1_0/part3_sam3_propainter.py \
      --frames   data/Project3/tennis \
      --output   results/part3_v1_0/tennis_part3_v1_0_propainter.mp4 \
      --prompt   "person . tennis racket . tennis ball ." \
      --gt_masks data/Project3/tennis_mask \
      --propainter_dir ProPainter --fp16
"""

import os, sys, cv2, numpy as np, argparse, subprocess, shutil
from pathlib import Path
from typing import List, Optional, Tuple


# ─────────────────────────────────────────────
# I/O helpers
# ─────────────────────────────────────────────

def load_sorted_paths(folder):
    p = Path(folder).resolve()
    if not p.exists():
        raise FileNotFoundError(f"Folder not found: {folder}")
    paths = sorted([f for f in p.iterdir()
                    if f.suffix.lower() in (".jpg",".jpeg",".png")],
                   key=lambda f: f.name)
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
            cv2.imwrite(str(dst), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(f"[INFO] {len(src_paths)} frames prepared in: {dst_dir}")


def copy_video_result(results_dir, output_path):
    base = Path(results_dir)
    for search in [base, base/"frames", base/"frames"/"frames"]:
        mp4 = search / "inpaint_out.mp4"
        if mp4.exists():
            shutil.copy2(str(mp4), output_path)
            print(f"[INFO] Result saved: {output_path}")
            return
    raise FileNotFoundError(f"inpaint_out.mp4 not found under: {results_dir}")


# ─────────────────────────────────────────────
# Step 1: Grounding DINO
# ─────────────────────────────────────────────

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
    except ImportError:
        raise ImportError(
            "Grounding DINO not installed.\n"
            "Run: pip install groundingdino-py")


def detect_gdino(model, frame, text_prompt,
                  box_thresh=0.30, txt_thresh=0.25, device="cuda"):
    import torch, tempfile, os
    from groundingdino.util.inference import predict, load_image
    from groundingdino.util import box_ops

    H, W = frame.shape[:2]

    # Write frame to temp jpg so load_image can process it
    tmp_path = "/tmp/_gdino_input.jpg"
    cv2.imwrite(tmp_path, frame)
    _, img_t = load_image(tmp_path)

    boxes, logits, phrases = predict(
        model=model, image=img_t, caption=text_prompt,
        box_threshold=box_thresh, text_threshold=txt_thresh,
        device=device)

    if len(boxes) == 0:
        print("[WARN] Grounding DINO: no objects detected.")
        return [], [], []

    boxes_xyxy = box_ops.box_cxcywh_to_xyxy(boxes)
    boxes_xyxy = boxes_xyxy * torch.tensor([W,H,W,H], dtype=torch.float32)
    bboxes = [[int(v) for v in b.tolist()] for b in boxes_xyxy]
    scores = logits.tolist()

    print(f"[INFO] Grounding DINO detected {len(bboxes)} objects:")
    for bbox, label, score in zip(bboxes, phrases, scores):
        print(f"  '{label}'  score={score:.3f}  bbox={bbox}")

    return bboxes, phrases, scores


def visualize_detections(frame, bboxes, labels, scores, save_path):
    vis = frame.copy()
    for bbox, label, score in zip(bboxes, labels, scores):
        x1,y1,x2,y2 = bbox
        cv2.rectangle(vis, (x1,y1),(x2,y2),(0,255,0),2)
        cv2.putText(vis, f"{label} {score:.2f}",
                    (x1, max(y1-5,10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5,(0,255,0),1)
    cv2.imwrite(save_path, vis)
    print(f"[INFO] Detection visualization: {save_path}")


# ─────────────────────────────────────────────
# Step 2: SAM2 propagation
# ─────────────────────────────────────────────

def run_sam2(frames_dir, bboxes, sam2_ckpt, sam2_cfg,
             masks_out_dir, dilation=10, device="cuda"):
    import torch
    try:
        from sam2.build_sam import build_sam2_video_predictor
    except ImportError:
        raise ImportError(
            "SAM2 not installed.\n"
            "Run: pip install git+https://github.com/facebookresearch/sam2.git")

    frame_paths = sorted(Path(frames_dir).glob("*.jpg"), key=lambda f: f.name)
    first = cv2.imread(str(frame_paths[0]))
    H, W  = first.shape[:2]
    N     = len(frame_paths)
    os.makedirs(masks_out_dir, exist_ok=True)

    if not bboxes:
        print("[WARN] No bboxes → saving empty masks.")
        for i in range(N):
            cv2.imwrite(os.path.join(masks_out_dir, f"{i:05d}.png"),
                        np.zeros((H,W), dtype=np.uint8))
        return N

    print(f"[INFO] SAM2 propagating {len(bboxes)} objects across {N} frames ...")
    predictor = build_sam2_video_predictor(sam2_cfg, sam2_ckpt, device=device)

    with torch.inference_mode():
        state = predictor.init_state(video_path=str(Path(frames_dir).resolve()))
        for obj_id, bbox in enumerate(bboxes):
            x1,y1,x2,y2 = bbox
            predictor.add_new_points_or_box(
                inference_state=state, frame_idx=0,
                obj_id=obj_id+1,
                box=np.array([[x1,y1,x2,y2]], dtype=np.float32))

        all_masks = np.zeros((N,H,W), dtype=np.uint8)
        for frame_idx, obj_ids, mask_logits in \
                predictor.propagate_in_video(state):
            combined = np.zeros((H,W), dtype=np.uint8)
            for ml in mask_logits:
                m = (ml[0].cpu().numpy() > 0.0).astype(np.uint8)
                combined = np.maximum(combined, m)
            all_masks[frame_idx] = combined

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,(dilation,dilation)) if dilation>0 else None
    for i, mask in enumerate(all_masks):
        out = cv2.dilate(mask,kernel) if (kernel is not None and mask.any()) else mask
        cv2.imwrite(os.path.join(masks_out_dir, f"{i:05d}.png"), out*255)

    print(f"[INFO] SAM2 masks saved: {masks_out_dir}")
    return N


# ─────────────────────────────────────────────
# Step 3: ProPainter
# ─────────────────────────────────────────────

def run_propainter(frames_dir, masks_dir, output_dir,
                   propainter_dir, width=432, height=240, fp16=False):
    pp = Path(propainter_dir).resolve()
    frames_dir = str(Path(frames_dir).resolve())
    masks_dir  = str(Path(masks_dir).resolve())
    output_dir = str(Path(output_dir).resolve())
    os.makedirs(output_dir, exist_ok=True)

    cmd = [sys.executable, str(pp/"inference_propainter.py"),
           "--video",  frames_dir,
           "--mask",   masks_dir,
           "--output", output_dir,
           "--width",  str(width),
           "--height", str(height),
           "--ref_stride",      "10",
           "--neighbor_length", "10",
           "--subvideo_length", "80"]
    if fp16:
        cmd.append("--fp16")

    print(f"[INFO] Running ProPainter ...")
    subprocess.run(cmd, check=True)
    print(f"[INFO] ProPainter done.")


# ─────────────────────────────────────────────
# Mask evaluation (J_M / J_R)
# ─────────────────────────────────────────────

def eval_masks(pred_dir, gt_dir):
    pred_paths = sorted(Path(pred_dir).glob("*.png"), key=lambda f: f.name)
    gt_paths   = sorted(Path(gt_dir).glob("*.png"),   key=lambda f: f.name)
    n = min(len(pred_paths), len(gt_paths))
    ious = []
    for pp, gp in zip(pred_paths[:n], gt_paths[:n]):
        pred = cv2.imread(str(pp), cv2.IMREAD_GRAYSCALE)
        gt   = cv2.imread(str(gp), cv2.IMREAD_GRAYSCALE)
        if pred.shape != gt.shape:
            pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]))
        pb = (pred>127).astype(bool)
        gb = (gt  >127).astype(bool)
        inter = (pb & gb).sum()
        union = (pb | gb).sum()
        ious.append(float(inter)/float(union) if union>0 else 1.0)
    jm = float(np.mean(ious))
    jr = float(np.mean([v>0.5 for v in ious]))
    print(f"  J_M : {jm:.4f}")
    print(f"  J_R : {jr:.4f}")
    print(f"  n   : {n} frames")
    return {"J_M": jm, "J_R": jr}


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

def run_part3(frames_dir, output_path, text_prompt,
              gdino_config, gdino_weights,
              sam2_checkpoint, sam2_config,
              propainter_dir,
              gt_masks_dir=None,
              dilation=10, box_thresh=0.30, txt_thresh=0.25,
              fps=24.0, fp16=False,
              tmp_dir="tmp_part3", device="cuda"):

    scene = Path(frames_dir).name
    tmp   = Path(tmp_dir) / scene
    frames_pp  = str(tmp / "frames")
    masks_pp   = str(tmp / "masks")
    results_pp = str(tmp / "results")
    os.makedirs(str(tmp), exist_ok=True)
    os.makedirs("results", exist_ok=True)

    # Step 1: prepare frames
    print("\n[Step 1] Preparing frames ...")
    prepare_jpg_frames(frames_dir, frames_pp)

    # Step 2: Grounding DINO on first frame
    print(f"\n[Step 2] Grounding DINO  prompt='{text_prompt}' ...")
    first_frame = cv2.imread(
        str(sorted(Path(frames_pp).glob("*.jpg"), key=lambda f: f.name)[0]))
    gdino = load_gdino(gdino_config, gdino_weights, device)
    bboxes, labels, scores = detect_gdino(
        gdino, first_frame, text_prompt,
        box_thresh=box_thresh, txt_thresh=txt_thresh, device=device)

    # Save detection visualization
    vis_path = f"results/{scene}_part3_detections.png"
    visualize_detections(first_frame, bboxes, labels, scores, vis_path)

    # Step 3: SAM2
    print(f"\n[Step 3] SAM2 segmentation ...")
    run_sam2(frames_pp, bboxes, sam2_checkpoint, sam2_config,
             masks_pp, dilation=dilation, device=device)

    # Step 4: Mask quality
    if gt_masks_dir and Path(gt_masks_dir).exists():
        print(f"\n[Step 4] Mask quality (J_M/J_R):")
        eval_masks(masks_pp, gt_masks_dir)
    else:
        print("\n[Step 4] Skipping mask eval (no --gt_masks provided)")

    # Step 5: ProPainter
    print(f"\n[Step 5] ProPainter inpainting ...")
    H, W = first_frame.shape[:2]
    run_propainter(frames_pp, masks_pp, results_pp,
                   propainter_dir, width=W, height=H, fp16=fp16)

    # Step 6: Copy result
    print(f"\n[Step 6] Saving output video ...")
    copy_video_result(results_pp, output_path)

    print(f"\n[DONE] Part 3 → {output_path}")


# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────

if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="Part 3: Grounding DINO + SAM2 + ProPainter")
    p.add_argument("--frames",   required=True)
    p.add_argument("--output",   required=True)
    p.add_argument("--prompt",   required=True,
                   help="e.g. 'person . bicycle .' or 'person . tennis racket . tennis ball .'")
    p.add_argument("--gdino_config",  default="weights/GroundingDINO_SwinT_OGC.py")
    p.add_argument("--gdino_weights", default="weights/groundingdino_swint_ogc.pth")
    p.add_argument("--sam2_ckpt",     default="sam2.1_hiera_large.pt")
    p.add_argument("--sam2_cfg",      default="configs/sam2.1/sam2.1_hiera_l.yaml")
    p.add_argument("--propainter_dir",default="ProPainter")
    p.add_argument("--gt_masks",  default=None)
    p.add_argument("--dilation",  type=int,   default=10)
    p.add_argument("--box_thresh",type=float, default=0.30)
    p.add_argument("--txt_thresh",type=float, default=0.25)
    p.add_argument("--fps",       type=float, default=24.0)
    p.add_argument("--fp16",      action="store_true")
    p.add_argument("--tmp_dir",   default="tmp_part3")
    p.add_argument("--device",    default="cuda")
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
        fps=args.fps,
        fp16=args.fp16,
        tmp_dir=args.tmp_dir,
        device=args.device,
    )

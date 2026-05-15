"""
Part 3 Direction C: Stable Diffusion Inpainting + ControlNet + Optical Flow Propagation
AIAA 3201 - Introduction to Computer Vision, Spring 2026

Use case: When ProPainter fails because the background is NEVER visible
(complete occlusion), SD inpainting generates plausible backgrounds on
keyframes, then optical flow propagates results to all frames.

Installation:
  pip install diffusers transformers accelerate xformers

Usage:
  CUDA_VISIBLE_DEVICES=1 python part3_v1_0/part3_diffusion.py \
      --frames   data/Project3/wild_video/frames_jpg \
      --masks    .work/part3_v1_0/wild/masks \
      --output   results/wild_part3_diffusion.mp4 \
      --prompt   "empty corridor background, clean floor, no people, photorealistic" \
      --keyframe_interval 10
"""

import os, sys, cv2, numpy as np, argparse
from pathlib import Path
from typing import List, Optional


# ─────────────────────────────────────────────
# I/O helpers
# ─────────────────────────────────────────────

def load_sorted_frames(folder: str) -> List[np.ndarray]:
    paths = sorted(
        [f for f in Path(folder).iterdir()
         if f.suffix.lower() in (".jpg",".jpeg",".png")],
        key=lambda f: f.name)
    if not paths:
        raise FileNotFoundError(f"No images in: {folder}")
    frames = [cv2.imread(str(p)) for p in paths]
    print(f"[INFO] Loaded {len(frames)} frames from {folder}")
    return frames


def load_sorted_masks(folder: str) -> List[np.ndarray]:
    paths = sorted(
        [f for f in Path(folder).iterdir()
         if f.suffix.lower() == ".png"],
        key=lambda f: f.name)
    masks = []
    for p in paths:
        m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        masks.append((m > 127).astype(np.uint8))
    print(f"[INFO] Loaded {len(masks)} masks from {folder}")
    return masks


def write_video(frames: List[np.ndarray], output_path: str, fps: float = 24.0):
    os.makedirs(str(Path(output_path).parent), exist_ok=True)
    H, W = frames[0].shape[:2]
    writer = cv2.VideoWriter(output_path,
                             cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (W, H))
    for f in frames:
        writer.write(f)
    writer.release()
    print(f"[INFO] Video saved: {output_path}")


# ─────────────────────────────────────────────
# Stable Diffusion Inpainting
# ─────────────────────────────────────────────

class SDInpainter:
    """
    Stable Diffusion Inpainting pipeline.
    Uses runwayml/stable-diffusion-inpainting for background generation.
    Falls back to cv2.inpaint if diffusers not available.
    """

    def __init__(self, device: str = "cuda",
                 model_id: str = "runwayml/stable-diffusion-inpainting"):
        self.device  = device
        self.pipe    = None
        self._load(model_id)

    def _load(self, model_id: str):
        try:
            import torch
            from diffusers import StableDiffusionInpaintPipeline

            self.pipe = StableDiffusionInpaintPipeline.from_pretrained(
                model_id,
                torch_dtype=torch.float16 if self.device == "cuda"
                            else torch.float32,
                safety_checker=None,
            ).to(self.device)

            # Speed optimizations
            try:
                self.pipe.enable_xformers_memory_efficient_attention()
            except Exception:
                pass
            self.pipe.enable_attention_slicing()
            print(f"[INFO] SD Inpainting loaded: {model_id} on {self.device}")

        except ImportError:
            print("[WARN] diffusers not installed → using cv2.inpaint fallback")
            print("       Run: pip install diffusers transformers accelerate")

    def inpaint(self, frame: np.ndarray, mask: np.ndarray,
                prompt: str,
                negative_prompt: str = "person, people, blurry, artifacts, distorted",
                num_steps: int = 30,
                guidance: float = 7.5,
                strength: float = 0.99) -> np.ndarray:
        """
        Inpaint masked region of frame using SD.
        mask: binary (0/1), 1 = region to fill.
        """
        if self.pipe is None or not mask.any():
            return self._cv2_fallback(frame, mask)

        from PIL import Image
        import torch

        H, W = frame.shape[:2]
        # Round to multiples of 8 for SD
        tW = (W // 8) * 8
        tH = (H // 8) * 8

        pil_img  = Image.fromarray(
            cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).resize((tW, tH))
        pil_mask = Image.fromarray(
            (mask * 255).astype(np.uint8)).resize((tW, tH), Image.NEAREST)

        with torch.no_grad():
            result = self.pipe(
                prompt=prompt,
                negative_prompt=negative_prompt,
                image=pil_img,
                mask_image=pil_mask,
                num_inference_steps=num_steps,
                guidance_scale=guidance,
                strength=strength,
            ).images[0]

        result_bgr = cv2.cvtColor(
            np.array(result.resize((W, H))), cv2.COLOR_RGB2BGR)

        # Only replace masked pixels
        m3  = mask[:, :, None].astype(np.float32)
        out = (result_bgr * m3 + frame * (1 - m3)).astype(np.uint8)
        return out

    @staticmethod
    def _cv2_fallback(frame: np.ndarray, mask: np.ndarray) -> np.ndarray:
        print("[INFO] Using cv2.inpaint fallback")
        return cv2.inpaint(frame, mask * 255,
                           inpaintRadius=5, flags=cv2.INPAINT_TELEA)


# ─────────────────────────────────────────────
# Optical Flow Propagation
# ─────────────────────────────────────────────

def warp_frame(src: np.ndarray, flow: np.ndarray) -> np.ndarray:
    """Warp src image using dense optical flow."""
    H, W = flow.shape[:2]
    map_x = (np.arange(W)[None, :] + flow[..., 0]).astype(np.float32)
    map_y = (np.arange(H)[:, None] + flow[..., 1]).astype(np.float32)
    return cv2.remap(src, map_x, map_y,
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def compute_flow(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Compute Farneback dense optical flow from src to dst."""
    s = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)
    d = cv2.cvtColor(dst, cv2.COLOR_BGR2GRAY)
    return cv2.calcOpticalFlowFarneback(
        s, d, None, 0.5, 3, 15, 3, 5, 1.2, 0)


def propagate_keyframe(kf_result: np.ndarray,
                        kf_orig:   np.ndarray,
                        tgt_frame: np.ndarray,
                        tgt_mask:  np.ndarray) -> np.ndarray:
    """
    Warp keyframe result to target frame using optical flow,
    then composite only over masked region.
    """
    if not tgt_mask.any():
        return tgt_frame

    flow   = compute_flow(kf_orig, tgt_frame)
    warped = warp_frame(kf_result, flow)

    m3  = tgt_mask[:, :, None].astype(np.float32)
    out = (warped * m3 + tgt_frame * (1 - m3)).astype(np.uint8)
    return out


# ─────────────────────────────────────────────
# Main pipeline
# ─────────────────────────────────────────────

def run_diffusion_inpainting(
        frames: List[np.ndarray],
        masks:  List[np.ndarray],
        prompt: str,
        negative_prompt: str,
        keyframe_interval: int,
        num_steps: int,
        guidance: float,
        device: str,
        model_id: str) -> List[np.ndarray]:
    """
    Full Direction C pipeline:
      1. Select keyframes every K frames
      2. SD inpainting on keyframes
      3. Optical flow propagation to all frames
    """
    N = len(frames)
    assert len(masks) == N, f"Frame/mask count mismatch: {N} vs {len(masks)}"

    # Select keyframes
    keyframe_ids = list(range(0, N, keyframe_interval))
    print(f"[INFO] {N} frames total, {len(keyframe_ids)} keyframes "
          f"(every {keyframe_interval} frames)")

    # Load SD model
    inpainter = SDInpainter(device=device, model_id=model_id)

    # Step 1: Inpaint keyframes
    print("\n[Step A] Inpainting keyframes with Stable Diffusion ...")
    kf_results = {}
    for kid in keyframe_ids:
        frame = frames[kid]
        mask  = masks[kid]
        if mask.any():
            print(f"  Keyframe {kid:03d}/{N} (mask coverage: "
                  f"{100*mask.mean():.1f}%) ...", end=" ", flush=True)
            result = inpainter.inpaint(
                frame, mask, prompt,
                negative_prompt=negative_prompt,
                num_steps=num_steps,
                guidance=guidance)
            print("done")
        else:
            result = frame.copy()
            print(f"  Keyframe {kid:03d}/{N} (no mask, skipped)")
        kf_results[kid] = result

    # Step 2: Propagate to all frames
    print("\n[Step B] Propagating to all frames via optical flow ...")
    results = [None] * N

    for i in range(N):
        frame = frames[i]
        mask  = masks[i]

        if i in kf_results:
            # Keyframe: use SD result directly
            results[i] = kf_results[i]
        elif not mask.any():
            # No mask: keep original
            results[i] = frame.copy()
        else:
            # Non-keyframe: find nearest keyframe and propagate
            nearest_kf = min(keyframe_ids, key=lambda k: abs(k - i))
            results[i] = propagate_keyframe(
                kf_results[nearest_kf],
                frames[nearest_kf],
                frame, mask)

        if (i + 1) % 20 == 0 or i == N - 1:
            print(f"  [{i+1:>3}/{N}] propagated")

    return results


# ─────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────

def run(frames_dir: str,
        masks_dir:  str,
        output_path: str,
        prompt: str,
        negative_prompt: str,
        keyframe_interval: int,
        num_steps: int,
        guidance: float,
        fps: float,
        device: str,
        model_id: str,
        save_keyframes: bool):

    frames = load_sorted_frames(frames_dir)
    masks  = load_sorted_masks(masks_dir)

    # Align lengths
    N = min(len(frames), len(masks))
    frames, masks = frames[:N], masks[:N]

    results = run_diffusion_inpainting(
        frames=frames, masks=masks,
        prompt=prompt,
        negative_prompt=negative_prompt,
        keyframe_interval=keyframe_interval,
        num_steps=num_steps,
        guidance=guidance,
        device=device,
        model_id=model_id)

    # Save keyframe comparison
    if save_keyframes:
        kf_dir = Path(output_path).parent / "keyframes_comparison"
        kf_dir.mkdir(exist_ok=True)
        for kid in range(0, N, keyframe_interval):
            orig   = frames[kid]
            result = results[kid]
            mask3  = masks[kid][:, :, None] * np.array([0,0,255],
                                                        dtype=np.uint8)
            orig_vis = cv2.addWeighted(orig, 0.7, mask3, 0.3, 0)
            compare  = np.hstack([orig_vis, result])
            cv2.imwrite(str(kf_dir / f"kf_{kid:05d}.jpg"), compare)
        print(f"[INFO] Keyframe comparisons saved: {kf_dir}")

    write_video(results, output_path, fps)
    print(f"\n[DONE] Direction C complete → {output_path}")


# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────

if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="Part 3 Direction C: SD Inpainting + Flow Propagation")
    p.add_argument("--frames",  required=True,
                   help="Input frame folder")
    p.add_argument("--masks",   required=True,
                   help="Mask folder (binary png, white=hole)")
    p.add_argument("--output",  required=True,
                   help="Output .mp4 path")
    p.add_argument("--prompt",  required=True,
                   help="Text description of desired background")
    p.add_argument("--negative_prompt",
                   default="person, people, blurry, artifacts, distorted, low quality",
                   help="Negative prompt for SD")
    p.add_argument("--keyframe_interval", type=int, default=10,
                   help="Run SD every N frames (default 10)")
    p.add_argument("--num_steps",  type=int,   default=30)
    p.add_argument("--guidance",   type=float, default=7.5)
    p.add_argument("--fps",        type=float, default=24.0)
    p.add_argument("--device",     default="cuda")
    p.add_argument("--model_id",
                   default="runwayml/stable-diffusion-inpainting",
                   help="HuggingFace model ID for SD inpainting")
    p.add_argument("--save_keyframes", action="store_true",
                   help="Save side-by-side keyframe comparison images")
    args = p.parse_args()

    run(
        frames_dir=args.frames,
        masks_dir=args.masks,
        output_path=args.output,
        prompt=args.prompt,
        negative_prompt=args.negative_prompt,
        keyframe_interval=args.keyframe_interval,
        num_steps=args.num_steps,
        guidance=args.guidance,
        fps=args.fps,
        device=args.device,
        model_id=args.model_id,
        save_keyframes=args.save_keyframes,
    )

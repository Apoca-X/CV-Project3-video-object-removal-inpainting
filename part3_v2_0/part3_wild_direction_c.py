"""
Direction C for the wild video: diffusion / ControlNet generative inpainting.

This script is intentionally separate from the SAM3 + ProPainter pipeline:

  SAM3 masks -> ProPainter -> Direction-C keyframe diffusion -> propagated video

It targets the long-occlusion failure mode where ProPainter cannot borrow the
hidden background from any other frame.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np


def patch_diffusers_compat() -> None:
    """Compatibility shim for this course env's diffusers/transformers mix."""
    import huggingface_hub

    if not hasattr(huggingface_hub, "cached_download"):
        huggingface_hub.cached_download = huggingface_hub.hf_hub_download

    import transformers.utils as transformers_utils

    constants = {
        "CONFIG_NAME": "config.json",
        "WEIGHTS_NAME": "pytorch_model.bin",
        "SAFE_WEIGHTS_NAME": "model.safetensors",
        "FLAX_WEIGHTS_NAME": "flax_model.msgpack",
    }
    for name, value in constants.items():
        if not hasattr(transformers_utils, name):
            setattr(transformers_utils, name, value)

    try:
        import transformers.modeling_utils as modeling_utils
        import transformers.utils.import_utils as import_utils

        modeling_utils.check_torch_load_is_safe = lambda: None
        import_utils.check_torch_load_is_safe = lambda: None
    except Exception:
        pass


def load_frame_dir(frame_dir: Path) -> List[np.ndarray]:
    paths = sorted(
        [p for p in frame_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")]
    )
    if not paths:
        raise FileNotFoundError(f"No frames found in {frame_dir}")
    frames = []
    for p in paths:
        img = cv2.imread(str(p))
        if img is None:
            raise FileNotFoundError(f"Cannot read frame {p}")
        frames.append(img)
    return frames


def load_video(path: Path) -> Tuple[List[np.ndarray], float]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video {path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    frames: List[np.ndarray] = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    if not frames:
        raise FileNotFoundError(f"No frames decoded from {path}")
    return frames, fps


def load_masks(mask_dir: Path, target_hw: Tuple[int, int]) -> np.ndarray:
    paths = sorted(mask_dir.glob("*.png"))
    if not paths:
        raise FileNotFoundError(f"No masks found in {mask_dir}")
    h, w = target_hw
    masks = []
    for p in paths:
        mask = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(f"Cannot read mask {p}")
        if mask.shape[:2] != (h, w):
            mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
        masks.append((mask > 127).astype(np.uint8))
    return np.stack(masks, axis=0)


def resize_like(frames: Sequence[np.ndarray], target_hw: Tuple[int, int]) -> List[np.ndarray]:
    h, w = target_hw
    return [
        cv2.resize(f, (w, h), interpolation=cv2.INTER_LINEAR)
        if f.shape[:2] != (h, w)
        else f
        for f in frames
    ]


def write_video(frames: Sequence[np.ndarray], output: Path, fps: float) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    writer = cv2.VideoWriter(
        str(output),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (w, h),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Cannot create video writer for {output}")
    for frame in frames:
        writer.write(frame)
    writer.release()


def dilate(mask: np.ndarray, ksize: int) -> np.ndarray:
    if ksize <= 1:
        return (mask > 0).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    return cv2.dilate((mask > 0).astype(np.uint8), kernel)


def make_canny_control(image_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 80, 160)
    edges[mask > 0] = 0
    return cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB)


def target_size(width: int, height: int) -> Tuple[int, int]:
    return max(64, (width // 8) * 8), max(64, (height // 8) * 8)


class DiffusionInpainter:
    def __init__(
        self,
        backend: str,
        sd_model: str,
        controlnet_model: str,
        device: str,
        allow_download: bool,
    ) -> None:
        patch_diffusers_compat()
        import torch

        self.backend = backend
        self.device = device
        self.uses_controlnet = False
        self.pipe = None
        dtype = torch.float16 if device.startswith("cuda") else torch.float32
        local_files_only = not allow_download

        if backend in ("auto", "controlnet"):
            try:
                from diffusers import ControlNetModel
                from diffusers.pipelines.controlnet.pipeline_controlnet_inpaint import (
                    StableDiffusionControlNetInpaintPipeline,
                )

                controlnet = ControlNetModel.from_pretrained(
                    controlnet_model,
                    torch_dtype=dtype,
                    local_files_only=local_files_only,
                )
                self.pipe = StableDiffusionControlNetInpaintPipeline.from_pretrained(
                    sd_model,
                    controlnet=controlnet,
                    torch_dtype=dtype,
                    local_files_only=local_files_only,
                    safety_checker=None,
                    requires_safety_checker=False,
                )
                self.uses_controlnet = True
                print(f"[INFO] Loaded ControlNet inpainting: {controlnet_model}")
            except Exception as exc:
                if backend == "controlnet":
                    raise RuntimeError(f"ControlNet backend unavailable: {exc}") from exc
                print(f"[WARN] ControlNet unavailable, falling back to SD: {exc}")

        if self.pipe is None:
            from diffusers import StableDiffusionInpaintPipeline

            self.pipe = StableDiffusionInpaintPipeline.from_pretrained(
                sd_model,
                torch_dtype=dtype,
                local_files_only=local_files_only,
                safety_checker=None,
                requires_safety_checker=False,
            )
            self.uses_controlnet = False
            print(f"[INFO] Loaded Stable Diffusion inpainting: {sd_model}")

        self.pipe = self.pipe.to(device)
        if hasattr(self.pipe, "enable_xformers_memory_efficient_attention"):
            try:
                self.pipe.enable_xformers_memory_efficient_attention()
            except Exception:
                pass

    def inpaint(
        self,
        image_bgr: np.ndarray,
        mask: np.ndarray,
        prompt: str,
        negative_prompt: str,
        steps: int,
        guidance_scale: float,
        strength: float,
        seed: int,
    ) -> np.ndarray:
        from PIL import Image
        import torch

        h, w = image_bgr.shape[:2]
        tw, th = target_size(w, h)
        image = Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)).resize(
            (tw, th), Image.BICUBIC
        )
        mask_image = Image.fromarray((mask > 0).astype(np.uint8) * 255).resize(
            (tw, th), Image.NEAREST
        )
        generator = (
            torch.Generator(device=self.device).manual_seed(seed)
            if self.device.startswith("cuda")
            else None
        )
        kwargs = {
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "image": image,
            "mask_image": mask_image,
            "num_inference_steps": steps,
            "guidance_scale": guidance_scale,
            "strength": strength,
            "generator": generator,
        }
        if self.uses_controlnet:
            control = Image.fromarray(make_canny_control(image_bgr, mask)).resize(
                (tw, th), Image.BICUBIC
            )
            kwargs["control_image"] = control
            kwargs["controlnet_conditioning_scale"] = 0.65
        with torch.no_grad():
            out = self.pipe(**kwargs).images[0]
        return cv2.cvtColor(np.asarray(out.resize((w, h), Image.BICUBIC)), cv2.COLOR_RGB2BGR)


def estimate_homography(src: np.ndarray, dst: np.ndarray) -> Optional[np.ndarray]:
    gray_src = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)
    gray_dst = cv2.cvtColor(dst, cv2.COLOR_BGR2GRAY)
    orb = cv2.ORB_create(2500)
    kp1, des1 = orb.detectAndCompute(gray_src, None)
    kp2, des2 = orb.detectAndCompute(gray_dst, None)
    if des1 is None or des2 is None or len(kp1) < 12 or len(kp2) < 12:
        return None
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = sorted(matcher.match(des1, des2), key=lambda m: m.distance)[:180]
    if len(matches) < 12:
        return None
    pts1 = np.float32([kp1[m.queryIdx].pt for m in matches])
    pts2 = np.float32([kp2[m.trainIdx].pt for m in matches])
    H, inliers = cv2.findHomography(pts1, pts2, cv2.RANSAC, 4.0)
    if H is None or inliers is None or int(inliers.sum()) < 10:
        return None
    return H


def choose_keyframes(n: int, mode: str, interval: int) -> List[int]:
    if mode == "middle":
        return [n // 2]
    ids = list(range(0, n, max(1, interval)))
    if ids[-1] != n - 1:
        ids.append(n - 1)
    return ids


def build_generation_mask(masks: np.ndarray, threshold: float, region: str) -> np.ndarray:
    persistent = (masks.mean(axis=0) >= threshold).astype(np.uint8)
    if region == "persistent":
        return persistent
    return np.maximum(masks.max(axis=0), persistent).astype(np.uint8)


def make_contact_sheet(
    frames: Sequence[np.ndarray],
    masks: np.ndarray,
    output_frames: Sequence[np.ndarray],
    output: Path,
) -> None:
    ids = [0, len(frames) // 2, len(frames) - 1]
    rows = []
    for idx in ids:
        overlay = frames[idx].copy()
        m = masks[idx] > 0
        overlay[m] = (0.45 * overlay[m] + 0.55 * np.array([0, 0, 255])).astype(np.uint8)
        rows.append(np.hstack([frames[idx], overlay, output_frames[idx]]))
    sheet = np.vstack(rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output), sheet)


def run(args: argparse.Namespace) -> Dict[str, object]:
    if args.hf_home:
        os.environ.setdefault("HF_HOME", args.hf_home)
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

    original = load_frame_dir(Path(args.frames))
    h, w = original[0].shape[:2]
    masks = load_masks(Path(args.masks), (h, w))
    n = min(len(original), len(masks))
    original = original[:n]
    masks = masks[:n]

    prop_frames, fps = load_video(Path(args.propainter_video))
    prop_frames = resize_like(prop_frames[:n], (h, w))
    if args.fps > 0:
        fps = args.fps

    generation_mask = build_generation_mask(
        masks, args.long_occlusion_threshold, args.region
    )
    generation_mask = dilate(generation_mask, args.mask_dilation)
    keyframes = choose_keyframes(n, args.keyframe_mode, args.keyframe_interval)
    print(
        f"[INFO] Direction C keyframes={keyframes}, "
        f"generation mask coverage={100.0 * float(generation_mask.mean()):.2f}%"
    )

    inpainter = DiffusionInpainter(
        backend=args.backend,
        sd_model=args.sd_model,
        controlnet_model=args.controlnet_model,
        device=args.device,
        allow_download=args.allow_download,
    )

    generated: Dict[int, np.ndarray] = {}
    for pos, idx in enumerate(keyframes):
        key_mask = generation_mask
        condition = original[idx] if args.condition_source == "original" else prop_frames[idx]
        print(f"[INFO] Generating keyframe {idx} ({pos + 1}/{len(keyframes)})")
        generated[idx] = inpainter.inpaint(
            condition,
            key_mask,
            args.prompt,
            args.negative_prompt,
            args.steps,
            args.guidance_scale,
            args.strength,
            args.seed + idx,
        )

    final_frames: List[np.ndarray] = []
    key_ids = sorted(generated)
    for i in range(n):
        nearest = min(key_ids, key=lambda k: abs(k - i))
        repaired = generated[nearest]
        if nearest != i and args.align_keyframes:
            H = estimate_homography(original[nearest], original[i])
            if H is not None:
                repaired = cv2.warpPerspective(
                    repaired,
                    H,
                    (w, h),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REFLECT,
                )

        region = generation_mask if args.region == "persistent" else masks[i]
        if args.region == "full_union":
            region = np.maximum(region, generation_mask)
        region = dilate(region, args.frame_mask_dilation)
        alpha = cv2.GaussianBlur(region.astype(np.float32), (args.blend_kernel, args.blend_kernel), 0)
        alpha = np.clip(alpha, 0.0, 1.0)[:, :, None]
        base = original[i] if args.base_source == "original" else prop_frames[i]
        blended = base.astype(np.float32) * (1.0 - alpha) + repaired.astype(np.float32) * alpha
        final_frames.append(np.clip(blended, 0, 255).astype(np.uint8))

    output = Path(args.output)
    write_video(final_frames, output, fps)
    if args.contact_sheet:
        make_contact_sheet(
            original,
            masks,
            final_frames,
            Path(args.contact_sheet),
        )

    meta = {
        "pipeline": "Direction C diffusion/ControlNet keyframe generative inpainting",
        "backend": "controlnet" if inpainter.uses_controlnet else "stable_diffusion",
        "frames": n,
        "fps": fps,
        "keyframes": keyframes,
        "region": args.region,
        "long_occlusion_threshold": args.long_occlusion_threshold,
        "generation_mask_coverage_pct": round(100.0 * float(generation_mask.mean()), 4),
        "prompt": args.prompt,
        "negative_prompt": args.negative_prompt,
        "output_video": str(output),
    }
    meta_path = Path(args.metadata) if args.metadata else output.with_suffix(".json")
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[DONE] Direction C video: {output}")
    print(f"[DONE] Metadata: {meta_path}")
    return meta


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Wild-video Direction C diffusion/ControlNet fallback")
    p.add_argument("--frames", default="data/Project3/wild_video/frames")
    p.add_argument("--masks", default="mask/part3_v2_0/wild")
    p.add_argument(
        "--propainter_video",
        default="results/part3_v2_0/wild_part3_v2_0_propainter.mp4",
    )
    p.add_argument(
        "--output",
        default="results/part3_v2_0/wild_part3_directionC_sd_fullmask.mp4",
    )
    p.add_argument(
        "--contact_sheet",
        default="figures/part3_v2_0/wild_part3_directionC_sd_fullmask_contact_sheet.jpg",
    )
    p.add_argument(
        "--metadata",
        default="figures/part3_v2_0/wild_part3_directionC_sd_fullmask.json",
    )
    p.add_argument("--backend", choices=["auto", "sd", "controlnet"], default="sd")
    p.add_argument("--sd_model", default="runwayml/stable-diffusion-inpainting")
    p.add_argument("--controlnet_model", default="lllyasviel/control_v11p_sd15_inpaint")
    p.add_argument("--allow_download", action="store_true")
    p.add_argument("--hf_home", default="")
    p.add_argument("--device", default="cuda")
    p.add_argument("--fps", type=float, default=29.97)
    p.add_argument("--region", choices=["persistent", "full", "full_union"], default="full")
    p.add_argument("--long_occlusion_threshold", type=float, default=0.55)
    p.add_argument("--mask_dilation", type=int, default=25)
    p.add_argument("--frame_mask_dilation", type=int, default=13)
    p.add_argument("--blend_kernel", type=int, default=41)
    p.add_argument("--keyframe_mode", choices=["middle", "interval"], default="middle")
    p.add_argument("--keyframe_interval", type=int, default=30)
    p.add_argument("--condition_source", choices=["original", "propainter"], default="original")
    p.add_argument("--base_source", choices=["original", "propainter"], default="original")
    p.add_argument("--align_keyframes", action="store_true")
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--strength", type=float, default=1.0)
    p.add_argument("--guidance_scale", type=float, default=11.0)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument(
        "--prompt",
        default=(
            "empty outdoor flower garden background, dense green plants and "
            "small flowers, natural daylight, photorealistic, clean background, no people"
        ),
    )
    p.add_argument(
        "--negative_prompt",
        default=(
            "person, human, body, face, head, hat, silhouette, shadow, dark blob, "
            "ghost, blurry, distorted, artifact, watermark, text"
        ),
    )
    args = p.parse_args()
    if args.blend_kernel % 2 == 0:
        args.blend_kernel += 1
    return args


if __name__ == "__main__":
    run(parse_args())

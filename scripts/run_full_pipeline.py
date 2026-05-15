"""
Run the complete Project 3 pipeline and regenerate report artifacts.

Outputs follow the project convention:
  results/  : final videos only
  mask/     : final per-frame masks
  figures/  : contact sheets, visualizations, evaluation tables
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Scene:
    key: str
    frame_dir: Path
    gt_masks: Optional[Path]
    fps: float
    part3_v1_prompt: str
    part3_v2_prompts: Sequence[str]


SCENES = [
    Scene(
        key="bmx",
        frame_dir=Path("data/Project3/bmx-trees"),
        gt_masks=Path("data/Project3/bmx-trees_mask"),
        fps=24.0,
        part3_v1_prompt="person . bicycle .",
        part3_v2_prompts=("person", "bicycle"),
    ),
    Scene(
        key="tennis",
        frame_dir=Path("data/Project3/tennis"),
        gt_masks=Path("data/Project3/tennis_mask"),
        fps=24.0,
        part3_v1_prompt="person . tennis racket .",
        part3_v2_prompts=("person", "tennis racket", "tennis ball"),
    ),
    Scene(
        key="wild",
        frame_dir=Path("data/Project3/wild_video/frames"),
        gt_masks=None,
        fps=29.97,
        part3_v1_prompt="person . hat .",
        part3_v2_prompts=("person", "hat"),
    ),
]


def resolve(path: Path | str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def ensure_clean_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def copy_pngs(src: Path, dst: Path) -> None:
    if not src.exists():
        raise FileNotFoundError(f"Mask source missing: {src}")
    ensure_clean_dir(dst)
    for p in sorted(src.glob("*.png")):
        shutil.copy2(p, dst / p.name)


def remove_if_exists(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path)
    elif path.exists():
        path.unlink()


def run_cmd(cmd: Sequence[str], env: Dict[str, str], dry_run: bool = False) -> None:
    print("\n[CMD] " + " ".join(cmd), flush=True)
    if dry_run:
        return
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)


def base_env(cuda_visible_devices: str) -> Dict[str, str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = cuda_visible_devices
    env.setdefault("HF_HUB_OFFLINE", "1")
    env.setdefault("TRANSFORMERS_OFFLINE", "1")
    env.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    return env


def load_images(directory: Path, grayscale: bool = False) -> List[np.ndarray]:
    paths = sorted(
        p for p in directory.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    flag = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
    out = []
    for p in paths:
        img = cv2.imread(str(p), flag)
        if img is not None:
            out.append(img)
    return out


def load_video(video_path: Path) -> List[np.ndarray]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    return frames


def mask_metrics(pred_dir: Path, gt_dir: Path) -> Dict[str, object]:
    pred = load_images(pred_dir, grayscale=True)
    gt = load_images(gt_dir, grayscale=True)
    n = min(len(pred), len(gt))
    if n == 0:
        return {"J_M": None, "J_R": None, "precision": None, "recall": None, "n_frames": 0}

    ious, precisions, recalls, coverages = [], [], [], []
    for p, g in zip(pred[:n], gt[:n]):
        if p.shape != g.shape:
            p = cv2.resize(p, (g.shape[1], g.shape[0]), interpolation=cv2.INTER_NEAREST)
        pb = p > 127
        gb = g > 127
        inter = float(np.logical_and(pb, gb).sum())
        union = float(np.logical_or(pb, gb).sum())
        pa = float(pb.sum())
        ga = float(gb.sum())
        ious.append(inter / union if union else 1.0)
        precisions.append(inter / pa if pa else (1.0 if ga == 0 else 0.0))
        recalls.append(inter / ga if ga else 1.0)
        coverages.append(pa / float(pb.size))

    arr = np.asarray(ious, dtype=np.float32)
    return {
        "J_M": round(float(arr.mean()), 4),
        "J_R": round(float((arr > 0.5).mean()), 4),
        "precision": round(float(np.mean(precisions)), 4),
        "recall": round(float(np.mean(recalls)), 4),
        "mask_coverage_pct": round(100.0 * float(np.mean(coverages)), 3),
        "n_frames": n,
    }


def overlay_mask(frame: np.ndarray, mask: np.ndarray) -> np.ndarray:
    if mask.shape[:2] != frame.shape[:2]:
        mask = cv2.resize(mask, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_NEAREST)
    out = frame.copy()
    idx = mask > 127
    if idx.any():
        out[idx] = (0.45 * out[idx] + 0.55 * np.array([0, 0, 255])).astype(np.uint8)
    return out


def put_label(img: np.ndarray, label: str) -> np.ndarray:
    out = img.copy()
    h, w = out.shape[:2]
    bar = max(26, h // 16)
    cv2.rectangle(out, (0, 0), (w, bar), (0, 0, 0), -1)
    cv2.putText(
        out,
        label,
        (8, min(bar - 7, 24)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return out


def make_contact_sheet(
    scene: Scene,
    method: str,
    video_path: Path,
    mask_dir: Optional[Path],
    out_path: Path,
) -> None:
    input_frames = load_images(resolve(scene.frame_dir))
    output_frames = load_video(video_path)
    masks = load_images(mask_dir, grayscale=True) if mask_dir and mask_dir.exists() else []
    n = min(len(input_frames), len(output_frames))
    if masks:
        n = min(n, len(masks))
    if n == 0:
        raise RuntimeError(f"No frames available for contact sheet: {method}/{scene.key}")

    ids = sorted(set([0, n // 2, n - 1]))
    rows = []
    for idx in ids:
        inp = input_frames[idx]
        out = output_frames[idx]
        if out.shape[:2] != inp.shape[:2]:
            out = cv2.resize(out, (inp.shape[1], inp.shape[0]), interpolation=cv2.INTER_LINEAR)
        if masks:
            ov = overlay_mask(inp, masks[idx])
        else:
            ov = inp.copy()
        rows.append(
            np.hstack([
                put_label(inp, f"{scene.key} input f{idx:04d}"),
                put_label(ov, f"{method} mask"),
                put_label(out, f"{method} output"),
            ])
        )
    ensure_dir(out_path.parent)
    cv2.imwrite(str(out_path), np.vstack(rows))


def write_evaluation(rows: List[Dict[str, object]], out_json: Path, out_md: Path) -> None:
    ensure_dir(out_json.parent)
    out_json.write_text(json.dumps({"results": rows}, indent=2), encoding="utf-8")

    lines = [
        "# Project 3 Evaluation",
        "",
        "Quantitative video PSNR/SSIM is omitted for mandatory clips because clean background ground truth is unavailable. This follows the TA update; video quality is assessed qualitatively from the generated videos and contact sheets.",
        "",
        "| Scene | Method | J_M | J_R | Precision | Recall | Coverage % | Frames | Video Eval | Output |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for r in rows:
        m = r.get("mask_metrics") or {}
        def fmt(v: object) -> str:
            return "N/A" if v is None else str(v)
        lines.append(
            f"| {r['scene']} | {r['method']} | {fmt(m.get('J_M'))} | {fmt(m.get('J_R'))} | "
            f"{fmt(m.get('precision'))} | {fmt(m.get('recall'))} | "
            f"{fmt(m.get('mask_coverage_pct'))} | {fmt(m.get('n_frames'))} | "
            f"{r['video_eval']} | `{r['output_video']}` |"
        )
    lines.extend([
        "",
        "Note: BMX and tennis GT masks are useful for mask-overlap diagnostics, but they are not clean background ground truth for video PSNR/SSIM. Tennis Part 3 v2.0 intentionally masks player, racket, and ball, so its IoU against the provided person-focused GT can be lower even when object-removal quality is better qualitatively.",
    ])
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def cleanup_results_non_videos() -> None:
    for p in resolve("results").rglob("*"):
        if p.is_file() and p.suffix.lower() != ".mp4":
            p.unlink()


def run_part1(scene: Scene, env: Dict[str, str], dry_run: bool) -> Dict[str, object]:
    output = resolve(f"results/part1/{scene.key}_part1_yolo.mp4")
    ensure_dir(output.parent)
    run_cmd([
        sys.executable,
        "part1/part1_handcrafted.py",
        "--input", str(scene.frame_dir),
        "--output", str(output.relative_to(ROOT)),
        "--weights", "yolov8n-seg.pt",
        "--dilation", "15",
        "--buffer_size", "20",
        "--fps", str(scene.fps),
        "--save_masks",
    ], env, dry_run)
    if not dry_run:
        generated = output.parent / f"masks_part1_{scene.frame_dir.name}"
        copy_pngs(generated, resolve(f"mask/part1/{scene.key}"))
        remove_if_exists(generated)
    return {"method": "part1_yolo", "output": output, "mask_dir": resolve(f"mask/part1/{scene.key}")}


def run_part2(scene: Scene, env: Dict[str, str], args: argparse.Namespace) -> Dict[str, object]:
    output = resolve(f"results/part2/{scene.key}_part2_sam2.mp4")
    tmp = resolve(".work/part2")
    ensure_dir(output.parent)
    run_cmd([
        sys.executable,
        "part2/part2_sam2_propainter.py",
        "--frames", str(scene.frame_dir),
        "--output", str(output.relative_to(ROOT)),
        "--propainter_dir", "ProPainter",
        "--tmp_dir", str(tmp.relative_to(ROOT)),
        "--dilation", "10",
        "--fps", str(scene.fps),
        "--fp16",
    ], env, args.dry_run)
    if not args.dry_run:
        tmp_scene = tmp / scene.frame_dir.name / "masks"
        copy_pngs(tmp_scene, resolve(f"mask/part2/{scene.key}"))
    return {"method": "part2_sam2", "output": output, "mask_dir": resolve(f"mask/part2/{scene.key}")}


def run_part3_v1(scene: Scene, env: Dict[str, str], args: argparse.Namespace) -> Dict[str, object]:
    output = resolve(f"results/part3_v1_0/{scene.key}_part3_v1_0_propainter.mp4")
    tmp_root = resolve(".work/part3_v1_0")
    ensure_dir(output.parent)
    if scene.key == "tennis":
        cmd = [
            sys.executable,
            "part3_v1_0/part3_auto_tennis_gdino_sam2_propainter.py",
            "--frames", str(scene.frame_dir),
            "--output", str(output.relative_to(ROOT)),
            "--prompt", scene.part3_v1_prompt,
            "--gt_masks", str(scene.gt_masks) if scene.gt_masks else "",
            "--propainter_dir", "ProPainter",
            "--tmp_dir", str(tmp_root.relative_to(ROOT)),
            "--dilation", "6",
            "--auto_tennis_refine",
            "--fp16",
        ]
        if scene.gt_masks is None:
            cmd.remove("--gt_masks")
            cmd.remove("")
        run_cmd(cmd, env, args.dry_run)
        mask_src = tmp_root / scene.frame_dir.name / "masks_final"
    else:
        cmd = [
            sys.executable,
            "part3_v1_0/part3_sam3_propainter.py",
            "--frames", str(scene.frame_dir),
            "--output", str(output.relative_to(ROOT)),
            "--prompt", scene.part3_v1_prompt,
            "--propainter_dir", "ProPainter",
            "--tmp_dir", str(tmp_root.relative_to(ROOT)),
            "--dilation", "8",
            "--fp16",
        ]
        if scene.gt_masks:
            cmd.extend(["--gt_masks", str(scene.gt_masks)])
        run_cmd(cmd, env, args.dry_run)
        mask_src = tmp_root / scene.frame_dir.name / "masks"
    if not args.dry_run:
        copy_pngs(mask_src, resolve(f"mask/part3_v1_0/{scene.key}"))
        move_detection_figures(scene)
    return {"method": "part3_v1_0", "output": output, "mask_dir": resolve(f"mask/part3_v1_0/{scene.key}")}


def move_detection_figures(scene: Scene) -> None:
    ensure_dir(resolve("figures/detections"))
    candidates = [
        resolve(f"results/{scene.frame_dir.name}_part3_detections.png"),
        resolve(f"results/{scene.frame_dir.name}_main_detections.png"),
    ]
    for p in candidates:
        if p.exists():
            shutil.move(str(p), str(resolve(f"figures/detections/{p.stem}.png")))


def run_part3_v2(scene: Scene, env: Dict[str, str], args: argparse.Namespace) -> Dict[str, object]:
    output = resolve(f"results/part3_v2_0/{scene.key}_part3_v2_0_propainter.mp4")
    ensure_dir(output.parent)
    cmd = [
        sys.executable,
        "part3_v2_0/part3_sam3_pipeline.py",
        "--frames", str(scene.frame_dir),
        "--output", str(output.relative_to(ROOT)),
        "--model_dir", "weights/modelscope_sam3",
        "--propainter_dir", "ProPainter",
        "--tmp_dir", ".work/part3_v2_0",
        "--mask_output_dir", f"mask/part3_v2_0/{scene.key}",
        "--dilation", "1",
        "--score_threshold", "0.35",
        "--mask_threshold", "0.5",
        "--max_components", "8",
        "--max_instances_per_prompt", "4",
        "--temporal_radius", "15",
        "--cleanup_tmp",
        "--fp16",
    ]
    for prompt in scene.part3_v2_prompts:
        cmd.extend(["--prompt", prompt])
    if scene.gt_masks:
        cmd.extend(["--gt_masks", str(scene.gt_masks)])
    run_cmd(cmd, env, args.dry_run)
    return {"method": "part3_v2_0", "output": output, "mask_dir": resolve(f"mask/part3_v2_0/{scene.key}")}


def run_direction_c(env: Dict[str, str], args: argparse.Namespace) -> Dict[str, object]:
    output = resolve("results/part3_v2_0/wild_part3_v2_0_directionC_sd.mp4")
    ensure_dir(output.parent)
    run_cmd([
        sys.executable,
        "part3_v2_0/part3_wild_direction_c.py",
        "--backend", "sd",
        "--masks", "mask/part3_v2_0/wild",
        "--propainter_video", "results/part3_v2_0/wild_part3_v2_0_propainter.mp4",
        "--output", str(output.relative_to(ROOT)),
        "--contact_sheet", "figures/part3_v2_0/wild_part3_v2_0_directionC_sd_contact_sheet.jpg",
        "--metadata", "figures/part3_v2_0/wild_part3_v2_0_directionC_sd.json",
        "--device", "cuda",
    ], env, args.dry_run)
    return {"method": "part3_v2_0_directionC_sd", "output": output, "mask_dir": resolve("mask/part3_v2_0/wild")}


def evaluate_and_visualize(records: List[Dict[str, object]]) -> None:
    rows: List[Dict[str, object]] = []
    scene_by_key = {s.key: s for s in SCENES}
    for rec in records:
        scene = scene_by_key[rec["scene"]]
        mask_dir = rec["mask_dir"]
        output = rec["output"]
        metrics = mask_metrics(mask_dir, resolve(scene.gt_masks)) if scene.gt_masks else None
        video_eval = "qualitative only (no clean background GT)"
        if output.exists():
            make_contact_sheet(
                scene,
                rec["method"],
                output,
                mask_dir,
                resolve(f"figures/contact_sheets/{rec['method']}_{scene.key}.jpg"),
            )
        rows.append({
            "scene": scene.key,
            "method": rec["method"],
            "mask_metrics": metrics,
            "video_eval": video_eval,
            "output_video": str(output.relative_to(ROOT)),
        })
    write_evaluation(
        rows,
        resolve("figures/tables/evaluation.json"),
        resolve("figures/tables/evaluation.md"),
    )


def run_davis(env: Dict[str, str], args: argparse.Namespace) -> None:
    manifest = resolve("data/Project3_DAVIS/manifest.json")
    if not manifest.exists():
        print("[WARN] DAVIS manifest not found; skipping DAVIS extension.")
        return
    run_cmd([
        sys.executable,
        "part3_v2_0/run_davis_extension.py",
        "--manifest", str(manifest.relative_to(ROOT)),
        "--mask_source", "sam3",
        "--sequences", args.davis_sequences,
        "--output_root", "results/part3_v2_0/davis_extension",
        "--mask_output_root", "mask/davis_extension",
        "--figure_root", "figures/davis_extension",
        "--work_root", ".work/davis_extension",
        "--fp16",
    ], env, args.dry_run)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run full Project 3 pipeline")
    p.add_argument("--cuda_visible_devices", default="0")
    p.add_argument("--clean", action="store_true", help="Clear results/mask/figures/.work before running.")
    p.add_argument("--dry_run", action="store_true")
    p.add_argument("--skip_part1", action="store_true")
    p.add_argument("--skip_part2", action="store_true")
    p.add_argument("--skip_part3_v1", action="store_true")
    p.add_argument("--skip_part3_v2", action="store_true")
    p.add_argument("--skip_direction_c", action="store_true")
    p.add_argument("--include_davis", action="store_true")
    p.add_argument("--davis_sequences", default="all")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    env = base_env(args.cuda_visible_devices)

    if args.clean:
        for path in ["results", "mask", "figures", ".work"]:
            ensure_clean_dir(resolve(path))
    else:
        for path in ["results", "mask", "figures", ".work"]:
            ensure_dir(resolve(path))
    ensure_dir(resolve("figures/tables"))

    records: List[Dict[str, object]] = []
    for scene in SCENES:
        print(f"\n========== Scene: {scene.key} ==========", flush=True)
        if not args.skip_part1:
            r = run_part1(scene, env, args.dry_run)
            records.append({"scene": scene.key, **r})
        if not args.skip_part2:
            r = run_part2(scene, env, args)
            records.append({"scene": scene.key, **r})
        if not args.skip_part3_v1:
            r = run_part3_v1(scene, env, args)
            records.append({"scene": scene.key, **r})
        if not args.skip_part3_v2:
            r = run_part3_v2(scene, env, args)
            records.append({"scene": scene.key, **r})

    if not args.skip_direction_c and not args.skip_part3_v2:
        r = run_direction_c(env, args)
        records.append({"scene": "wild", **r})

    if not args.dry_run:
        evaluate_and_visualize(records)
        cleanup_results_non_videos()
        if args.include_davis:
            run_davis(env, args)
            cleanup_results_non_videos()
        shutil.rmtree(resolve(".work"), ignore_errors=True)

    print("\n[DONE] Full pipeline finished.")
    print("       videos : results/")
    print("       masks  : mask/")
    print("       figures: figures/")


if __name__ == "__main__":
    main()

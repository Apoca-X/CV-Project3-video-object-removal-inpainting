"""
Run the Part 3 pipeline on the prepared DAVIS extension subset.

Two modes are supported:

  --mask_source sam3  : SAM3 text-prompted masks -> ProPainter -> mask metrics
  --mask_source gt    : DAVIS GT masks -> ProPainter, useful as an inpainting upper bound
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np


def load_manifest(path: Path) -> Dict[str, object]:
    if not path.exists():
        raise FileNotFoundError(f"Manifest not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def copy_masks(src_dir: Path, dst_dir: Path) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    for i, p in enumerate(sorted(src_dir.glob("*.png"))):
        shutil.copy2(p, dst_dir / f"{i:05d}.png")


def prepare_frames(src_dir: Path, dst_dir: Path) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    for i, p in enumerate(sorted(src_dir.glob("*"))):
        if p.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        img = cv2.imread(str(p))
        if img is None:
            continue
        cv2.imwrite(str(dst_dir / f"{i:05d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])


def copy_video_result(results_dir: Path, output_path: Path) -> None:
    for candidate in [
        results_dir / "inpaint_out.mp4",
        results_dir / "frames" / "inpaint_out.mp4",
        results_dir / "frames" / "frames" / "inpaint_out.mp4",
    ]:
        if candidate.exists():
            output_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(candidate, output_path)
            return
    raise FileNotFoundError(f"Cannot find ProPainter output under {results_dir}")


def eval_masks(pred_dir: Path, gt_dir: Path) -> Dict[str, object]:
    pred = sorted(pred_dir.glob("*.png"))
    gt = sorted(gt_dir.glob("*.png"))
    n = min(len(pred), len(gt))
    ious, precisions, recalls = [], [], []
    for pp, gp in zip(pred[:n], gt[:n]):
        p = cv2.imread(str(pp), cv2.IMREAD_GRAYSCALE) > 127
        g = cv2.imread(str(gp), cv2.IMREAD_GRAYSCALE) > 127
        if p.shape != g.shape:
            p = cv2.resize(p.astype(np.uint8), (g.shape[1], g.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        inter = float(np.logical_and(p, g).sum())
        union = float(np.logical_or(p, g).sum())
        pa = float(p.sum())
        ga = float(g.sum())
        ious.append(inter / union if union else 1.0)
        precisions.append(inter / pa if pa else (1.0 if ga == 0 else 0.0))
        recalls.append(inter / ga if ga else 1.0)
    arr = np.asarray(ious, dtype=np.float32)
    return {
        "J_M": round(float(arr.mean()), 4),
        "J_R": round(float((arr > 0.5).mean()), 4),
        "precision": round(float(np.mean(precisions)), 4),
        "recall": round(float(np.mean(recalls)), 4),
        "n_frames": n,
    }


def run_propainter(frames_dir: Path, masks_dir: Path, result_dir: Path, propainter_dir: Path, fp16: bool) -> None:
    sample = cv2.imread(str(next(frames_dir.glob("*.jpg"))))
    h, w = sample.shape[:2]
    cmd = [
        sys.executable,
        str(propainter_dir / "inference_propainter.py"),
        "--video", str(frames_dir.resolve()),
        "--mask", str(masks_dir.resolve()),
        "--output", str(result_dir.resolve()),
        "--width", str(w),
        "--height", str(h),
        "--ref_stride", "10",
        "--neighbor_length", "10",
        "--subvideo_length", "80",
    ]
    if fp16:
        cmd.append("--fp16")
    subprocess.run(cmd, check=True)


def run_sam3_sequence(
    item: Dict[str, object],
    args: argparse.Namespace,
    seq_out: Path,
    work_seq: Path,
    mask_root: Path,
) -> Dict[str, object]:
    output_video = seq_out / f"{item['sequence']}_sam3_propainter.mp4"
    tmp_dir = work_seq / "tmp_sam3"
    final_mask_dir = mask_root / "sam3" / str(item["sequence"])
    cmd = [
        sys.executable,
        "part3_v2_0/part3_sam3_pipeline.py",
        "--frames", str(item["frames"]),
        "--output", str(output_video),
        "--model_dir", args.model_dir,
        "--propainter_dir", args.propainter_dir,
        "--gt_masks", str(item["masks"]),
        "--tmp_dir", str(tmp_dir),
        "--mask_output_dir", str(final_mask_dir),
        "--dilation", str(args.dilation),
        "--score_threshold", str(args.score_threshold),
        "--mask_threshold", str(args.mask_threshold),
        "--max_area_ratio", str(args.max_area_ratio),
        "--max_components", str(args.max_components),
        "--max_instances_per_prompt", str(args.max_instances_per_prompt),
        "--temporal_radius", str(args.temporal_radius),
    ]
    for prompt in item.get("prompts", []):
        cmd.extend(["--prompt", str(prompt)])
    if args.fp16:
        cmd.append("--fp16")
    subprocess.run(cmd, check=True)
    pred_dir = final_mask_dir
    return {
        "sequence": item["sequence"],
        "mask_source": "sam3",
        "prompts": item.get("prompts", []),
        "metrics": eval_masks(pred_dir, Path(str(item["masks"]))),
        "output_video": str(output_video),
    }


def run_gt_sequence(
    item: Dict[str, object],
    args: argparse.Namespace,
    seq_out: Path,
    work_seq: Path,
    mask_root: Path,
) -> Dict[str, object]:
    frames_dir = work_seq / "gt" / "frames"
    masks_dir = mask_root / "gt" / str(item["sequence"])
    result_dir = work_seq / "gt" / "propainter_raw"
    output_video = seq_out / f"{item['sequence']}_gtmask_propainter.mp4"
    prepare_frames(Path(str(item["frames"])), frames_dir)
    copy_masks(Path(str(item["masks"])), masks_dir)
    run_propainter(frames_dir, masks_dir, result_dir, Path(args.propainter_dir), args.fp16)
    copy_video_result(result_dir, output_video)
    return {
        "sequence": item["sequence"],
        "mask_source": "gt",
        "metrics": eval_masks(masks_dir, Path(str(item["masks"]))),
        "output_video": str(output_video),
    }


def write_markdown(results: List[Dict[str, object]], output: Path) -> None:
    lines = [
        "# DAVIS Extension Evaluation",
        "",
        "| Sequence | Mask Source | J_M | J_R | Precision | Recall | Output |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for r in results:
        m = r["metrics"]
        lines.append(
            f"| {r['sequence']} | {r['mask_source']} | {m['J_M']} | {m['J_R']} | "
            f"{m['precision']} | {m['recall']} | `{r['output_video']}` |"
        )
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description="Run Part 3 on prepared DAVIS subset")
    p.add_argument("--manifest", default="data/Project3_DAVIS/manifest.json")
    p.add_argument("--output_root", default="results/part3_v2_0/davis_extension")
    p.add_argument("--mask_output_root", default="mask/davis_extension")
    p.add_argument("--figure_root", default="figures/davis_extension")
    p.add_argument("--work_root", default=".work/davis_extension")
    p.add_argument("--mask_source", choices=["sam3", "gt"], default="sam3")
    p.add_argument("--sequences", default="all")
    p.add_argument("--model_dir", default="weights/modelscope_sam3")
    p.add_argument("--propainter_dir", default="ProPainter")
    p.add_argument("--dilation", type=int, default=3)
    p.add_argument("--score_threshold", type=float, default=0.4)
    p.add_argument("--mask_threshold", type=float, default=0.5)
    p.add_argument("--max_area_ratio", type=float, default=0.35)
    p.add_argument("--max_components", type=int, default=8)
    p.add_argument("--max_instances_per_prompt", type=int, default=4)
    p.add_argument("--temporal_radius", type=int, default=15)
    p.add_argument("--fp16", action="store_true")
    p.add_argument("--keep_work", action="store_true")
    args = p.parse_args()

    manifest = load_manifest(Path(args.manifest))
    wanted = None if args.sequences == "all" else {s.strip() for s in args.sequences.split(",") if s.strip()}
    items = [
        item for item in manifest["sequences"]
        if wanted is None or item["sequence"] in wanted
    ]
    if not items:
        raise RuntimeError("No DAVIS sequences selected")

    output_root = Path(args.output_root)
    mask_root = Path(args.mask_output_root)
    figure_root = Path(args.figure_root)
    work_root = Path(args.work_root)
    output_root.mkdir(parents=True, exist_ok=True)
    mask_root.mkdir(parents=True, exist_ok=True)
    figure_root.mkdir(parents=True, exist_ok=True)
    work_root.mkdir(parents=True, exist_ok=True)
    results: List[Dict[str, object]] = []
    for item in items:
        seq_out = output_root / str(item["sequence"])
        work_seq = work_root / str(item["sequence"])
        seq_out.mkdir(parents=True, exist_ok=True)
        work_seq.mkdir(parents=True, exist_ok=True)
        print(f"[INFO] Running {item['sequence']} ({args.mask_source})")
        if args.mask_source == "gt":
            results.append(run_gt_sequence(item, args, seq_out, work_seq, mask_root))
        else:
            results.append(run_sam3_sequence(item, args, seq_out, work_seq, mask_root))
        if not args.keep_work:
            shutil.rmtree(work_seq, ignore_errors=True)

    json_path = figure_root / f"davis_extension_{args.mask_source}.json"
    md_path = figure_root / f"davis_extension_{args.mask_source}.md"
    json_path.write_text(json.dumps({"results": results}, indent=2), encoding="utf-8")
    write_markdown(results, md_path)
    print(f"[DONE] {json_path}")
    print(f"[DONE] {md_path}")


if __name__ == "__main__":
    main()

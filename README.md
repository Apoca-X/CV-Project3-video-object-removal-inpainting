# Video Object Removal and Inpainting

Course project for CV Project 3: Video Object Removal and Inpainting.

The repository contains three required stages and two Part 3 exploration
versions. Part 1 and Part 2 are preserved as baselines. Part 3 v1.0 is kept as
a comparison method. Part 3 v2.0 is the final report-facing pipeline.

## Repository Layout

| Path | Purpose |
|---|---|
| `part1/` | Classical baseline: YOLOv8 mask extraction plus hand-crafted OpenCV/temporal inpainting. |
| `part2/` | SAM2 mask extraction plus ProPainter. |
| `part3_v1_0/` | Part 3 v1.0 comparison method; improves masks but still misses the tennis ball in some frames. |
| `part3_v2_0/` | Part 3 v2.0 final method: SAM3(ModelScope) masks, ProPainter, wild-video Direction C diffusion fallback, DAVIS extension. |
| `scripts/run_full_pipeline.py` | One-command runner for Part 1, Part 2, Part 3 v1.0, Part 3 v2.0, evaluation, and visualizations. |
| `PROJECT_PIPELINE.md` | Detailed artifact map and method summary for report writing. |

## Output Convention

Generated artifacts are separated by type:

```text
results/    final videos only
mask/       final per-frame binary masks
figures/    contact sheets, detection visualizations, JSON/Markdown tables
```

Main output subfolders:

```text
results/part1/
results/part2/
results/part3_v1_0/
results/part3_v2_0/
results/part3_v2_0/davis_extension/

mask/part1/{bmx,tennis,wild}/
mask/part2/{bmx,tennis,wild}/
mask/part3_v1_0/{bmx,tennis,wild}/
mask/part3_v2_0/{bmx,tennis,wild}/
mask/davis_extension/sam3/<sequence>/

figures/contact_sheets/
figures/detections/
figures/tables/
figures/davis_extension/
figures/part3_v2_0/
```

## Environment Setup

Create a clean Python environment and install the project dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For CUDA machines, install the PyTorch build that matches the local CUDA driver
before installing the remaining packages. The pipeline also expects these
external assets:

| Asset | Expected location | Used by |
|---|---|---|
| ProPainter source code | `ProPainter/` | Part 2, Part 3 |
| ProPainter checkpoints | `weights/ProPainter.pth`, `weights/raft-things.pth`, `weights/recurrent_flow_completion.pth` | ProPainter |
| SAM2 checkpoint/config | `sam2.1_hiera_large.pt`, `configs/sam2.1/sam2.1_hiera_l.yaml` | Part 2, Part 3 v1.0 |
| GroundingDINO checkpoint/config | `weights/groundingdino_swint_ogc.pth`, `weights/GroundingDINO_SwinT_OGC.py` | Part 3 v1.0 |
| SAM3(ModelScope) weights | `weights/modelscope_sam3/` | Part 3 v2.0 |
| YOLOv8 segmentation weights | `yolov8n-seg.pt` or auto-downloaded by Ultralytics | Part 1 |
| Project frames/masks | `data/Project3/` | Required clips |
| DAVIS subset manifest | `data/Project3_DAVIS/manifest.json` | DAVIS extension |

Large datasets and checkpoints are intentionally excluded from git. Place them
at the paths above before running the full pipeline.

## Full Reproduction

Run all mandatory scenes, both Part 3 versions, Direction C for wild video, and
the DAVIS extension:

```bash
python scripts/run_full_pipeline.py --clean --include_davis
```

This command clears and regenerates `results/`, `mask/`, `figures/`, and
`.work/`. The final `.work/` directory is removed automatically after success.

Useful variants:

```bash
# Mandatory project clips only, without DAVIS.
python scripts/run_full_pipeline.py --clean

# Skip the slower Part 3 v1.0 comparison.
python scripts/run_full_pipeline.py --clean --skip_part3_v1

# Print commands without running them.
python scripts/run_full_pipeline.py --dry_run
```

## Evaluation and Visualization

`scripts/run_full_pipeline.py` includes the complete evaluation/visualization
flow:

- Copies final masks into `mask/`.
- Keeps final videos in `results/`.
- Computes mask IoU metrics against available masks for BMX and tennis.
- Marks wild-video quantitative metrics as qualitative-only because clean
  background ground truth is unavailable, following the TA update.
- Generates contact sheets under `figures/contact_sheets/`.
- Moves detection visualizations to `figures/detections/`.
- Writes aggregate tables to `figures/tables/evaluation.md` and
  `figures/tables/evaluation.json`.
- Runs the DAVIS extension when `--include_davis` is set and writes
  `figures/davis_extension/davis_extension_sam3.md`.

The latest regenerated tables are:

- `figures/tables/evaluation.md`
- `figures/davis_extension/davis_extension_sam3.md`

## Method Summary

Part 1 uses YOLOv8 segmentation masks and a hand-crafted inpainting strategy.
Its masks are coarse and the result is mainly a required baseline.

Part 2 replaces the mask stage with SAM2 and uses ProPainter. BMX is already
strong, but tennis misses the ball/racket/shadow in some frames and wild video
fails because the person always hides the same background region.

Part 3 v1.0 explores stronger prompt-driven detection/segmentation with
ProPainter. It is retained as an ablation because it improves some masks but
does not reliably remove the tennis ball.

Part 3 v2.0 uses the SAM3(ModelScope) mask pipeline with text prompts,
instance filtering, connected-component cleanup, temporal filtering, and
tennis-specific small-object refinement. It then runs ProPainter. For wild
video, Direction C additionally applies Stable Diffusion inpainting over the
SAM3 long-occlusion region because ProPainter cannot borrow a background that
never appears in the input video.

## Current Limitations

- Tennis shadow removal remains imperfect; it is recorded as a limitation.
- Wild-video diffusion improves the persistent occlusion case, but boundary and
  texture consistency can still be visible.
- DAVIS extension quality varies by sequence. `camel`, `dog`, `goat`, and
  `motocross-bumps` are strong examples; `breakdance` and `drift-chicane`
  illustrate weaker prompt/mask cases.

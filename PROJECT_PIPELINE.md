# Project Pipeline and Artifact Map

## Part 1: Hand-Crafted Baseline

Part 1 is implemented in `part1/`. It is kept as a required classical baseline:
YOLOv8 is used to obtain coarse object masks, and the removed region is filled
with hand-crafted propagation/OpenCV inpainting. The result quality is limited,
especially when masks are incomplete or when background motion is complex, but
it satisfies the required non-deep inpainting baseline.

Outputs:

- Videos: `results/part1/{bmx,tennis,wild}_part1_yolo.mp4`
- Masks: `mask/part1/{bmx,tennis,wild}/`

## Part 2: SAM2 + ProPainter

Part 2 is implemented in `part2/`. SAM2 gives stronger object masks than YOLOv8,
and ProPainter performs temporal video inpainting. BMX works well. Tennis is
limited by missing small/attached objects such as the tennis ball, racket, and
shadow. Wild video remains difficult because the person occupies nearly the same
location throughout the clip, so ProPainter cannot borrow the hidden background
from other frames.

Outputs:

- Videos: `results/part2/{bmx,tennis,wild}_part2_sam2.mp4`
- Masks: `mask/part2/{bmx,tennis,wild}/`

## Part 3 v1.0: First Exploration Method

Part 3 v1.0 is kept in `part3_v1_0/`. It uses stronger prompt-driven detection
and segmentation around the Part 2 pipeline. This version is useful for
comparison and shows improvement over Part 2, but the tennis ball is still not
removed reliably, so it is not the final report-facing method.

Outputs:

- Videos: `results/part3_v1_0/{bmx,tennis,wild}_part3_v1_0_propainter.mp4`
- Masks: `mask/part3_v1_0/{bmx,tennis,wild}/`

## Part 3 v2.0: SAM3(ModelScope) + ProPainter

Part 3 v2.0 is the current best pipeline in `part3_v2_0/`.

1. Convert frames to ProPainter-compatible JPEG sequence.
2. Use SAM3(ModelScope) with text prompts to segment target objects.
3. Denoise masks with instance score/area filters, connected-component cleanup,
   and temporal consistency filtering.
4. Apply scene-specific small-object refinement for tennis-ball removal.
5. Run ProPainter with the final masks.
6. For wild video, additionally run Direction C diffusion inpainting because
   the true background is never visible in the input video.

Outputs:

- Videos: `results/part3_v2_0/`
- Masks: `mask/part3_v2_0/{bmx,tennis,wild}/`
- Evaluation and visualizations: `figures/part3_v2_0/`, `figures/tables/`

Known limitations:

- Tennis-player shadow is not always detected accurately and is reported as a
  limitation.
- The wild-video diffusion result is more plausible than ProPainter alone, but
  the generated region can still have texture and boundary inconsistency.

## DAVIS Dataset Extension

The DAVIS extension is prepared by `part3_v2_0/prepare_davis_dataset.py`
and run by `part3_v2_0/run_davis_extension.py`.

The prepared subset is stored at `data/Project3_DAVIS/` with frames, masks, and a
manifest. Final extension videos stay under
`results/part3_v2_0/davis_extension/`; masks are copied to
`mask/davis_extension/`; metrics tables are written to `figures/davis_extension/`.

## Standard Artifact Locations

| Artifact type | Path |
|---|---|
| Final videos | `results/` |
| Final masks | `mask/` |
| Report figures/contact sheets | `figures/` |
| Evaluation tables/JSON | `figures/` |
| Temporary frames/cache | `.work/`, `tmp_*` |

## One-command Reproduction

The full pipeline runner regenerates all final videos, masks, contact sheets,
and evaluation tables:

```bash
CUDA_VISIBLE_DEVICES=1 conda run --no-capture-output -n cv \
  python scripts/run_full_pipeline.py \
  --clean \
  --include_davis \
  --cuda_visible_devices 1
```

`--clean` clears `results/`, `mask/`, `figures/`, and `.work/` before running.
The latest full verification completed successfully with one GPU.

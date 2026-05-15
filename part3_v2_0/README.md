# Part 3 v2.0: SAM3(ModelScope) + ProPainter + Direction C

This is the current best Part 3 pipeline. It keeps the Part 2 ProPainter
inpainting backend, but upgrades masks with a text-prompted SAM3 pipeline and
uses diffusion inpainting only for the wild-video long-occlusion failure case.

## Output Policy

- Final videos: `results/part3_v2_0/`
- Final masks: `mask/part3_v2_0/<scene>/`
- Report figures/tables: `figures/part3_v2_0/` and `figures/davis_extension/`
- Temporary workspaces: `tmp_part3_sam3/` or `.work/`; safe to delete after masks
  have been copied to `mask/`.

## Main Pipeline

```bash
CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
conda run --no-capture-output -n cv \
  python part3_v2_0/part3_sam3_pipeline.py \
  --frames data/Project3/bmx-trees \
  --output results/part3_v2_0/bmx_part3_v2_0_propainter.mp4 \
  --mask_output_dir mask/part3_v2_0/bmx \
  --prompt person --prompt bicycle \
  --model_dir weights/modelscope_sam3 \
  --gt_masks data/Project3/bmx-trees_mask \
  --propainter_dir ProPainter --fp16
```

Recommended prompts:

| Scene | Prompts |
|---|---|
| `bmx` | `person`, `bicycle` |
| `tennis` | `person`, `tennis racket`, `tennis ball` |
| `wild` | `person`, `hat` |

The mask stage applies SAM3 instance filtering, connected-component denoising,
temporal filtering, and scene-specific refinement for small tennis-ball masks.

## Direction C: Wild Video

ProPainter fails on the wild video because the background behind the person is
never visible. The recommended fallback is Stable Diffusion inpainting over the
SAM3 long-occlusion mask; ControlNet remains as an ablation.

```bash
CUDA_VISIBLE_DEVICES=1 conda run --no-capture-output -n cv \
  python part3_v2_0/part3_wild_direction_c.py \
  --backend sd \
  --masks mask/part3_v2_0/wild \
  --output results/part3_v2_0/wild_part3_directionC_sd_fullmask.mp4 \
  --contact_sheet figures/part3_v2_0/wild_part3_directionC_sd_fullmask_contact_sheet.jpg \
  --metadata figures/part3_v2_0/wild_part3_directionC_sd_fullmask.json \
  --device cuda
```

The current report recommendation is the SD output. The ControlNet variant is
kept as an ablation because it introduced dark foreground-like artifacts on this
clip.

## DAVIS Extension

Prepare the project-style DAVIS subset:

```bash
conda run --no-capture-output -n cv \
  python part3_v2_0/prepare_davis_dataset.py \
  --download --extract \
  --sequences default \
  --link_mode symlink
```

Run SAM3 masks plus ProPainter:

```bash
CUDA_VISIBLE_DEVICES=1,2,3,4 conda run --no-capture-output -n cv \
  python part3_v2_0/run_davis_extension.py \
  --manifest data/Project3_DAVIS/manifest.json \
  --mask_source sam3 \
  --output_root results/part3_v2_0/davis_extension \
  --mask_output_root mask/davis_extension \
  --figure_root figures/davis_extension \
  --fp16
```

Run the GT-mask upper bound:

```bash
CUDA_VISIBLE_DEVICES=1 conda run --no-capture-output -n cv \
  python part3_v2_0/run_davis_extension.py \
  --manifest data/Project3_DAVIS/manifest.json \
  --mask_source gt \
  --output_root results/part3_v2_0/davis_extension \
  --mask_output_root mask/davis_extension \
  --figure_root figures/davis_extension \
  --fp16
```

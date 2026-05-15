# Project 3 Evaluation

Quantitative video PSNR/SSIM is omitted for mandatory clips because clean background ground truth is unavailable. This follows the TA update; video quality is assessed qualitatively from the generated videos and contact sheets.

| Scene | Method | J_M | J_R | Precision | Recall | Coverage % | Frames | Video Eval | Output |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| bmx | part1_yolo | 0.2278 | 0.0 | 0.236 | 0.7357 | 7.738 | 80 | qualitative only (no clean background GT) | `results/part1/bmx_part1_yolo.mp4` |
| bmx | part2_sam2 | 0.416 | 0.1625 | 0.4168 | 0.995 | 4.313 | 80 | qualitative only (no clean background GT) | `results/part2/bmx_part2_sam2.mp4` |
| bmx | part3_v1_0 | 0.4493 | 0.3125 | 0.4505 | 0.9934 | 3.996 | 80 | qualitative only (no clean background GT) | `results/part3_v1_0/bmx_part3_v1_0_propainter.mp4` |
| bmx | part3_v2_0 | 0.56 | 0.7125 | 0.5743 | 0.9572 | 3.146 | 80 | qualitative only (no clean background GT) | `results/part3_v2_0/bmx_part3_v2_0_propainter.mp4` |
| tennis | part1_yolo | 0.5202 | 0.9429 | 0.8072 | 0.5894 | 7.574 | 70 | qualitative only (no clean background GT) | `results/part1/tennis_part1_yolo.mp4` |
| tennis | part2_sam2 | 0.5762 | 1.0 | 0.9505 | 0.5943 | 6.564 | 70 | qualitative only (no clean background GT) | `results/part2/tennis_part2_sam2.mp4` |
| tennis | part3_v1_0 | 0.2957 | 0.0429 | 0.3728 | 0.6058 | 17.896 | 70 | qualitative only (no clean background GT) | `results/part3_v1_0/tennis_part3_v1_0_propainter.mp4` |
| tennis | part3_v2_0 | 0.4195 | 0.0 | 0.8188 | 0.4689 | 6.222 | 70 | qualitative only (no clean background GT) | `results/part3_v2_0/tennis_part3_v2_0_propainter.mp4` |
| wild | part1_yolo | N/A | N/A | N/A | N/A | N/A | N/A | qualitative only (no clean background GT) | `results/part1/wild_part1_yolo.mp4` |
| wild | part2_sam2 | N/A | N/A | N/A | N/A | N/A | N/A | qualitative only (no clean background GT) | `results/part2/wild_part2_sam2.mp4` |
| wild | part3_v1_0 | N/A | N/A | N/A | N/A | N/A | N/A | qualitative only (no clean background GT) | `results/part3_v1_0/wild_part3_v1_0_propainter.mp4` |
| wild | part3_v2_0 | N/A | N/A | N/A | N/A | N/A | N/A | qualitative only (no clean background GT) | `results/part3_v2_0/wild_part3_v2_0_propainter.mp4` |
| wild | part3_v2_0_directionC_sd | N/A | N/A | N/A | N/A | N/A | N/A | qualitative only (no clean background GT) | `results/part3_v2_0/wild_part3_v2_0_directionC_sd.mp4` |

Note: BMX and tennis GT masks are useful for mask-overlap diagnostics, but they are not clean background ground truth for video PSNR/SSIM. Tennis Part 3 v2.0 intentionally masks player, racket, and ball, so its IoU against the provided person-focused GT can be lower even when object-removal quality is better qualitatively.

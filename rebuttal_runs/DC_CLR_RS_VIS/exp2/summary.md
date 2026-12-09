# Exp2 controlled matrix summary

Fixed-LQ test: DIV2K valid 100 + LSDIR val 250 per task; last-step checkpoints; mean over seeds 42/43/44; paired image bootstrap for deltas.

## DIV2K

| Task | A0 PSNR | GCM PSNR (Δ) | OCAB PSNR (Δ) | GCM 95% CI | OCAB 95% CI |
|---|---|---|---|---|---|
| T1_contrast_jpeg | 17.036 | 19.037 (+1.529, 1/3 seeds) | 16.720 (-0.316, 3/3 seeds) | [+1.015, +2.126] | [-0.483, -0.133] |
| T2_motion_jpeg | 25.322 | 26.552 (+1.229, 3/3 seeds) | 25.684 (+0.362, 3/3 seeds) | [+1.053, +1.391] | [+0.265, +0.459] |
| T3_jpeg_only | 30.068 | fail | 30.968 (+0.900, 3/3 seeds) | NA | [+0.821, +0.979] |

Failed (non-finite checkpoint or inference) runs: T1_contrast_jpeg_A1_swin_sg_gcm_seed42, T1_contrast_jpeg_A1_swin_sg_gcm_seed43, T3_jpeg_only_A1_swin_sg_gcm_seed42, T3_jpeg_only_A1_swin_sg_gcm_seed43, T3_jpeg_only_A1_swin_sg_gcm_seed44. These cells are excluded from means and marked `fail`; see the run-level JSON for details.

## LSDIR

| Task | A0 PSNR | GCM PSNR (Δ) | OCAB PSNR (Δ) | GCM 95% CI | OCAB 95% CI |
|---|---|---|---|---|---|
| T1_contrast_jpeg | 17.162 | 18.166 (+0.489, 1/3 seeds) | 16.979 (-0.183, 3/3 seeds) | [+0.223, +0.776] | [-0.259, -0.100] |
| T2_motion_jpeg | 22.432 | 23.399 (+0.967, 3/3 seeds) | 22.837 (+0.405, 3/3 seeds) | [+0.883, +1.055] | [+0.361, +0.451] |
| T3_jpeg_only | 27.030 | fail | 27.928 (+0.898, 3/3 seeds) | NA | [+0.844, +0.958] |

Failed (non-finite checkpoint or inference) runs: T1_contrast_jpeg_A1_swin_sg_gcm_seed42, T1_contrast_jpeg_A1_swin_sg_gcm_seed43, T3_jpeg_only_A1_swin_sg_gcm_seed42, T3_jpeg_only_A1_swin_sg_gcm_seed43, T3_jpeg_only_A1_swin_sg_gcm_seed44. These cells are excluded from means and marked `fail`; see the run-level JSON for details.

## Interactions

- **DIV2K**: status = partial_due_to_failed_GCM_runs; jpeg_GCM_reference = None; GCM_contrast_n_valid_seeds = 1; GCM_motion_n_valid_seeds = 3; GCM_contrast_minus_motion = +0.300; OCAB_motion_minus_contrast = +0.678; contrast_GCM_minus_OCAB = +1.845; motion_OCAB_minus_GCM = -0.867; ranking_reversal_contrast_vs_motion = False
- **LSDIR**: status = partial_due_to_failed_GCM_runs; jpeg_GCM_reference = None; GCM_contrast_n_valid_seeds = 1; GCM_motion_n_valid_seeds = 3; GCM_contrast_minus_motion = -0.478; OCAB_motion_minus_contrast = +0.588; contrast_GCM_minus_OCAB = +0.672; motion_OCAB_minus_GCM = -0.562; ranking_reversal_contrast_vs_motion = False

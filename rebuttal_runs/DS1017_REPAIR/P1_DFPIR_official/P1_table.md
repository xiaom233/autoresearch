# P1 official DFPIR 5D with official CLIP prompts

rows=8400 duplicates=0 missing_cells=0 lq_hash_mismatch=0 lq_unknown=0

| Dataset | Overall PSNR/SSIM/LPIPS | deg1 | deg2 | deg3 |
|---|---|---|---|---|
| DIV2K | 19.291/0.5663/0.4999 | 23.374 | 17.046 | 17.452 |
| LSDIR | 18.212/0.5266/0.4875 | 22.155 | 16.155 | 16.327 |

Prompt mapping: GT task label (oracle task label), official CLIP encoder; 14 denoise-sigma25 / 8 motion-deblur / 2 lowlight. Mixed/compression-only fallbacks disclosed.
Official checkpoint sha `db0b4130...`; same hybrid fixed-LQ test as DS-1017.

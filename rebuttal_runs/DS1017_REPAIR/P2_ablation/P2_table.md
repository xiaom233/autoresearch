# P2 DS-1017 six-cell ablation

A Random / B Qwen / C DC* / D DC / E DC+RS / F Full loop

| Cell | DIV2K PSNR/SSIM/LPIPS | LSDIR PSNR/SSIM/LPIPS |
|---|---|---|
| A Random | 16.659/0.4809/0.5405 | 15.620/0.4396/0.5342 |
| B Qwen | 21.216/0.6513/0.4779 | 19.520/0.5904/0.4739 |
| C DC* (coarse categories) | 23.766/0.6643/0.4598 | 21.888/0.6110/0.4501 |
| D DC (plain Swin) | 26.932/0.7582/0.3868 | 24.571/0.7021/0.3823 |
| E DC+RS (strategy) | 26.971/0.7556/0.3869 | 24.550/0.7008/0.3815 |
| F Full loop (adaptive R0/R1) | 27.633/0.7711/0.3793 | 25.177/0.7153/0.3738 |

Paired scene-level bootstrap (10k) is in `P2_differences.csv`. A-F use the same plain Swin+SG training protocol, E6-B setA support validation/checkpoint selection and hybrid fixed-LQ + LPIPS test. B reuses the exp40 Qwen+Direct+Swin weights (same Qwen DC, same architecture/hyperparameters; setA support re-selection); its DC input follows the original Qwen protocol on exp41 challenge supports. C uses new DS-1017 agent runs restricted to the simplified skill's representative-function pool on the same setA supports (coarse major categories, no sub-types). D-C therefore isolates the perception-pool granularity (coarse vs fine DC), with B-C comparisons also reflecting the different DC-input support.

# P2 DS-1017 six-cell ablation

A Random / B Qwen (blocked) / C DC* (blocked) / D DC / E DC+RS / F Full loop

| Cell | DIV2K PSNR/SSIM/LPIPS | LSDIR PSNR/SSIM/LPIPS |
|---|---|---|
| A Random | 16.659/0.4809/0.5405 | 15.620/0.4396/0.5342 |
| D DC (plain Swin) | 26.932/0.7582/0.3868 | 24.571/0.7021/0.3823 |
| E DC+RS (strategy) | 26.971/0.7556/0.3869 | 24.550/0.7008/0.3815 |
| F Full loop (adaptive R0/R1) | 27.633/0.7711/0.3793 | 25.177/0.7153/0.3738 |
| B Qwen | blocked | blocked |
| C DC* | blocked | blocked |

Paired scene-level bootstrap (10k) is in `P2_differences.csv`; B/C are blocked because the original Qwen protocol generator and coarse DC*/ADP implementation are not available.

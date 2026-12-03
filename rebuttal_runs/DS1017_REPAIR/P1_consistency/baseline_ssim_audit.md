# P1.2 baseline SSIM 口径审计（CPU）

冲突：论文主表使用旧“简化标量 SSIM”（X-Restormer DIV2K 0.6261），而 2026-07-16 修正后的标准 GPU 高斯核 SSIM（11×11, σ=1.5）为 0.8726；DS-1017 全部使用标准 SSIM。两套数不能拼在同一张表。

| Method | DIV2K old-simplified | DIV2K standard | LSDIR old-simplified | LSDIR standard |
|---|---:|---:|---:|---:|
| X-Restormer | 0.6261 | 0.8726 | 0.5680 | 0.8573 |
| AirNet | 0.5921 | 0.8437 | 0.5566 | 0.8368 |
| PromptIR | 0.6109 | 0.8712 | 0.5645 | 0.8593 |
| DFPIR | 0.5123 | 0.8292 | 0.4699 | 0.8110 |
| R2R | 0.5661 | 0.8058 | 0.5314 | 0.8069 |
| DCPT | 0.5839 | 0.8044 | 0.5334 | 0.8097 |
| DATPRL-IR | 0.5319 | 0.7700 | 0.4990 | 0.7767 |
| N2N | 0.6169 | 0.8711 | 0.5657 | 0.8568 |
| N2N-ft | 0.6275 | 0.8717 | 0.5649 | 0.8538 |
| DIP | 0.5894 | 0.8624 | 0.4957 | 0.8389 |
| mambairv2 | 0.5501 | 0.8493 | 0.5127 | 0.8385 |
| DATPRL-IR_5task | 0.5672 | 0.7965 | 0.5261 | 0.8124 |
| AgenticIR | 0.6060 | 0.8766 | 0.5397 | 0.8371 |
| exp40-Best | 0.6488 | 0.9275 | 0.5892 | 0.9142 |
| DFPIR-ft | 0.2318 | 0.8084 | 0.2550 | 0.8045 |

## 结论/建议

1. 旧 trans CSV 的 SSIM 列来自旧简化标量实现，不能与新标准 SSIM 混用；论文表若使用 0.6261 等值，应标注旧口径或替换。
2. 标准口径的 baseline SSIM 可从 per-method 的逐挑战 CSV（由 2026-07-16 修正后的指标生成）重汇总，nontrans `all_methods_comparison.csv` 与其一致；X-Restormer DIV2K 0.8726、LSDIR 0.8573。
3. 若审稿要求逐图可追溯，则需用原 checkpoint 在固定 LQ 上重评 PSNR/SSIM/LPIPS（P1.2 full re-eval，尚未执行）；当前报告用 per-challenge 标准 SSIM 汇总作为可追溯的替代。
4. DS-1017、SIDD、E6 系列全部使用标准 11×11 Gaussian SSIM；主表应统一到该实现。

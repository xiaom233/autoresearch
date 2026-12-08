# SIDD validation full 1,280 blocks (40 scenes x 32)

Merged: original test1120 (keys 160..1279) + new support-scene 160 (keys 0..159).
Support overlap: 5 blocks (keys 0/32/64/96/128).

| Method | full1280 PSNR | SSIM | LPIPS | test1120 PSNR | Δ(full−1120) | balanced40 | per-scene macro | missing |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| M_blind | 30.634 | 0.6949 | 0.4143 | 30.503 | +0.131 | 30.873 | 30.634 | 0 |
| DFPIR-official-clip25 | 26.424 | 0.5308 | 0.5419 | 26.465 | -0.041 | 26.872 | 26.424 | 0 |
| DFPIR-blinded | 31.395 | 0.8205 | 0.3935 | 31.218 | +0.177 | 32.102 | 31.395 | 0 |
| E4-SIDD-skill | 30.588 | 0.6743 | 0.4512 | 30.533 | +0.056 | 31.170 | 30.588 | 0 |
| E4-SIDD-rule | 21.312 | 0.6909 | 0.7400 | 21.625 | -0.313 | 21.765 | 21.312 | 0 |
| X-Restormer | 31.954 | 0.7163 | 0.4213 | 32.014 | -0.060 | 32.514 | 31.954 | 0 |
| AgenticIR (adapted; SR excl.) | 31.812 | 0.7900 | 0.4433 | 31.892 | -0.080 | 32.150 | 31.812 | 0 |
| PromptIR | 24.325 | 0.4061 | 0.5771 | 24.462 | -0.137 | 24.856 | 24.325 | 0 |
| DCPT-5D | 23.161 | 0.3908 | 0.5823 | 23.156 | +0.005 | 25.321 | 23.161 | 0 |
| R2R-5D | 22.772 | 0.3769 | 0.5855 | 22.530 | +0.242 | 22.767 | 22.772 | 0 |
| AirNet | 23.660 | 0.3846 | 0.5905 | 23.891 | -0.231 | 23.736 | 23.660 | 0 |
| DATPRL-IR-5Task | 16.057 | 0.2242 | 0.6598 | 15.673 | +0.384 | 17.933 | 16.057 | 0 |
| DATPRL-IR-CDD11 | 13.729 | 0.1846 | 0.6901 | 13.182 | +0.547 | 15.090 | 13.729 | 0 |
| N2N | 24.858 | 0.4141 | 0.5642 | 24.853 | +0.005 | 25.339 | 24.858 | 0 |
| N2N-ft | 22.852 | 0.3035 | 0.6162 | 22.832 | +0.020 | 23.141 | 22.852 | 0 |
| DIP | 26.152 | 0.7545 | 0.5754 | 25.774 | +0.378 | 27.535 | 26.152 | 0 |
| mambairv2 | 18.329 | 0.4257 | 0.6366 | 18.255 | +0.073 | 18.225 | 18.329 | 0 |
| DFPIR-ft | 31.982 | 0.7997 | 0.3638 | 31.837 | +0.145 | 32.481 | 31.982 | 0 |

`no_overlap1275` excludes the 5 support blocks; see JSON for detail.

**AgenticIR audit (2026-12-08)**: adapted (JPEG-CAR→noise50, SR excluded) 31.812; **pure SwinIR noise50 33.663** (JPEG-CAR step −1.85 dB), noise25 31.199; **in-domain SIDD-trained Restormer 39.929 / 0.9250 / 0.2957** (+9.295 vs M_blind, 40/40) is in-domain and is **not comparable** to the zero-shot methods in this table; it is kept as a separate toolset reference. See SIDD_BENCHMARK.md §3.6.
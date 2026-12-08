# P2 plain-Swin ablation (SG credited to RS)

Fixed backbone is plain Swin (no SimpleGate). D adds SG only; E adds the RS strategy (mostly Swin+SG plus scenario-specific configs); F adds CLR.

| Cell | DIV2K PSNR/SSIM/LPIPS | LSDIR PSNR/SSIM/LPIPS |
|---|---|---|
| A0 Random + Swin | 16.794/0.4850/0.5397 | 15.769/0.4441/0.5330 |
| B0 Qwen + Swin | 21.463/0.6575/0.4775 | 19.742/0.5948/0.4734 |
| C0 DC* + Swin | 23.812/0.6669/0.4573 | 21.854/0.6116/0.4495 |
| D0 DC + Swin | 27.293/0.7615/0.3880 | 24.795/0.7046/0.3825 |
| D DC + Swin+SG | 26.932/0.7582/0.3868 | 24.571/0.7021/0.3823 |
| E DC + RS | 26.971/0.7556/0.3869 | 24.550/0.7008/0.3815 |
| F Full loop | 27.633/0.7711/0.3793 | 25.177/0.7153/0.3738 |

Paired scene-level bootstrap (10k) is in `P2_swin_differences.csv`. All fixed-backbone cells use the same DS-1017 DC sources and the P2 protocol; D0 vs D isolates SimpleGate, E vs D0 is the full RS effect, E vs D is the scenario-specific part beyond the Swin+SG default. D0's blind_0020 entry uses its R1 corrected DC (blur_glass:3 + contrast_weaken_stretch:4; RSfix_0020_swin) because the R0 DC misidentified glass/stretch; the other 23 scenarios use the R0 DC (original D0 files kept as *_originalR0DC.*).

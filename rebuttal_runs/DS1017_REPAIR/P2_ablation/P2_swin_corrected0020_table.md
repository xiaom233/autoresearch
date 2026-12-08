# P2 plain-Swin ablation with corrected D0 (blind_0020 -> R1 DC)

D0 is R0-DC plain Swin for 23 scenarios; blind_0020 uses RSfix_0020_swin (R1 corrected DC: blur_glass:3 + contrast_weaken_stretch:4). Original files kept.

| Cell | DIV2K PSNR/SSIM/LPIPS | LSDIR PSNR/SSIM/LPIPS |
|---|---|---|
| A0 Random + Swin | 16.794/0.4851/0.5397 | 15.769/0.4441/0.5330 |
| B0 Qwen + Swin | 21.463/0.6575/0.4775 | 19.742/0.5948/0.4734 |
| C0 DC* + Swin | 23.812/0.6669/0.4573 | 21.854/0.6116/0.4495 |
| D0 DC + Swin (0020 R1 DC) | 27.293/0.7615/0.3880 | 24.795/0.7046/0.3825 |
| D DC + Swin+SG | 26.932/0.7582/0.3868 | 24.571/0.7021/0.3823 |
| E DC + RS | 26.971/0.7556/0.3869 | 24.550/0.7008/0.3815 |
| F Full | 27.633/0.7711/0.3793 | 25.177/0.7153/0.3738 |

blind_0020 (DIV2K/LSDIR PSNR): R0-DC plain Swin 13.441/12.964; R0-DC ColorPre 12.687/11.609; R1-DC plain Swin 16.632/15.949; R1-DC Swin+SG 16.955/16.295; R1-DC ColorPre+SG (F) 18.183/17.496; GCM NaN (lr5e-4 @5079, grad-clip1 @4580).
